# ROAR Architecture

Source of truth: `src/eartrust/models/roar.py` + `configs/model/roar.yaml`.
All module sizes are actual parameter counts of the frozen checkpoints
(`v1.0-ear` verifier, `v1.1-roar-telea` pipeline).

ROAR is a small trainable restoration stack wrapped around a frozen ear
verifier. One probe goes through: mask prediction -> mask-guided U-Net
restoration -> frozen embedding. Two probes are compared by cosine similarity
of their restored embeddings.

The primary method per the results table is the **restored path**: score pairs
from restored embeddings only. The `ReliabilityHead` branch is an evaluated
ablation (learned fusion 23.13% EER vs restored-only 22.11%) and is NOT
exported to ONNX.

## 1. Restored path (single probe)

```mermaid
flowchart TD
    In["Input: ear probe x<br/>112x112x3, [0,1]"]

    subgraph MP["MaskPredictor (0.10M, trainable)"]
        direction TB
        MP1["Encoder: 5x ConvNormAct<br/>3→16→32→64→64→64, stride-2 x3"]
        MP2["Mask head: 1x1 conv → bilinear upsample<br/>sigmoid → soft mask M, 112x112x1"]
        MP3["Severity head: global avg pool → Linear 64→1<br/>sigmoid → severity rho"]
        MP1 --> MP2
        MP1 --> MP3
    end

    Cat["concat(x, M)<br/>112x112x4"]

    subgraph Rest["MaskGuidedRestorer — small U-Net (0.24M, trainable)"]
        direction TB
        R1["Encoder: 4→16→32→64<br/>bottleneck: 64→128, stride-2 x3 total"]
        R2["Decoder: 128→64→32→16<br/>up-conv + skip connections"]
        R3["Output: 1x1 conv → 3 channels, sigmoid"]
        R1 --> R2
        R2 --> R3
    end

    Xr["Restored probe x_hat<br/>112x112x3"]
    V["EdgeFace-S verifier (3.65M, frozen)"]
    E["Embedding e_r<br/>512-d, L2-normalized"]

    In --> MP1
    In --> Cat
    MP2 --> Cat
    Cat --> R1
    R3 --> Xr
    Xr --> V
    V --> E
```

- `MaskPredictor` runs on the raw probe. Its encoder downsamples 8x (14x14),
  then a 1x1 conv predicts one mask channel which is bilinearly upsampled to
  112x112 and sigmoided. Severity is a global average pool + Linear 64->1.
- `MaskGuidedRestorer` is a U-Net on `concat(probe, mask)` (4 channels):
  encoder 4->16->32->64, bottleneck 64->128, decoder 128->64->32->16 with skip
  connections, then a 1x1 conv to 3 channels.
- The `EdgeFace-S` verifier is frozen; it maps the restored probe to a 512-d
  L2-normalized embedding.
- The `severity` scalar is only consumed by the `ReliabilityHead` ablation; it
  is not exported.
- In the deployed Telea pipeline the probe is Telea-prefilled on CPU before
  entering this path; training uses the same prefill distribution.

## 2. Pair scoring (what `pair_forward` runs)

Both probes of a pair go through the same restored path. The pair score is the
cosine similarity of the two restored embeddings; `tau` is the decision
threshold.

```mermaid
flowchart TD
    subgraph A["Probe A"]
        direction TB
        A1["x_a"] --> A2["MaskPredictor + Restorer"]
        A2 --> A3["EdgeFace-S (frozen)"]
        A3 --> A4["e_r(a)"]
    end

    subgraph B["Probe B"]
        direction TB
        B1["x_b"] --> B2["MaskPredictor + Restorer"]
        B2 --> B3["EdgeFace-S (frozen)"]
        B3 --> B4["e_r(b)"]
    end

    A4 --> S["s_r = cos(e_r(a), e_r(b))<br/>= e_r(a) · e_r(b)"]
    B4 --> S
    S --> D["genuine if s_r >= tau, else impostor"]
```

`pair_forward` also embeds the original (unrestored) probes to get `e_o(a)`,
`e_o(b)` and `s_o`, plus the two severity scalars. Those are inputs to the
`ReliabilityHead` ablation only; the deployed decision uses `s_r`.

## 3. Ablation only — ReliabilityHead (never exported)

```mermaid
flowchart TD
    O["Original path<br/>e_o(a), e_o(b), s_o"] --> H
    R["Restored path<br/>e_r(a), e_r(b), s_r"] --> H
    SV["Severities<br/>rho_a, rho_b"] --> H

    H["ReliabilityHead (0.27M, trainable)<br/>Linear(4x512+4 → 128) → SiLU → Dropout(0.1)<br/>→ Linear(128 → 64) → SiLU → Linear(64 → 3)"]
    H --> W["softmax → w_o, w_r<br/>fused s = w_o·s_o + w_r·s_r"]
    H --> G["gate logit z<br/>(returned; not used by the deployed path)"]
```

Learned fusion was evaluated and underperforms the restored-only score
(23.13% vs 22.11% EER). Only the restored path is exported and benchmarked.

## 4. Training graph (two stages, never exported)

### Stage 1 — MaskPredictor + Restorer (verifier frozen)

```mermaid
flowchart TD
    X["Occluded probe<br/>(Telea-prefilled)"] --> MP["MaskPredictor<br/>mask logits + severity"]
    MP --> R["MaskGuidedRestorer"]
    R --> Xr["Restored probe"]
    Xr --> V["Frozen EdgeFace-S"]
    V --> L1["Identity loss<br/>(cosine vs detached clean embedding)"]
     Xr --> L2["Visible-region L1<br/>vs clean probe"]
     Xr --> L2b["Masked-region L1 (v2/v3 config)<br/>vs clean probe"]
    MP --> L3["Mask BCE + severity L1<br/>vs target mask"]
    Xr --> L4["Adversarial loss (ROAR-G only)<br/>via PatchGAN discriminator (0.17M)"]
    L1 --> L["Total restoration loss"]
     L2 --> L
     L2b --> L
    L3 --> L
    L4 --> L
```

`configs/train/roar_v3_telea.yaml` adds to the stage-1 recipe: weighted
per-sample cell sampling (`occlusion.spec_weights`, severity-0.5 cells x3,
severity-0.3 x1.5), masked L1 at 0.3, adversarial (ROAR-G), and 36 epochs.

### Stage 2 — ReliabilityHead (restoration frozen)

```mermaid
flowchart TD
    E["Original + restored embeddings<br/>s_o, s_r (genuine vs impostor pairs)"] --> H["ReliabilityHead"]
    H --> F["Fused scores"]
    F --> L["Pairwise ranking loss<br/>genuine > impostor + margin"]
```

## 5. Edge export path (what actually runs on the Pi)

```mermaid
flowchart LR
    CKPT["roar_v1_telea.pt<br/>(HF tag v1.1-roar-telea)"] --> EXPORT["export_restored_path()<br/>torch.onnx.trace, opset 17"]
    EXPORT --> FP32["roar_fp32.onnx<br/>1.6 MB"]
    FP32 --> PTQ["quantize.py<br/>static INT8, 100 calibration images"]
    PTQ --> INT8["roar_int8.onnx<br/>0.5 MB"]
    INT8 --> PI["Pi 4B benchmark<br/>p50/p95, RAM, throttle"]
```

## Notes

- The exported ONNX contains the restored path only. Input: probe
  `(B, 3, 112, 112)`, float32 in `[0, 1]`, already Telea-prefilled. Output:
  embedding `(B, 512)`, L2-normalized. The verifier wrapper does the
  `[0,1] -> [-1,1]` rescale inside the exported graph.
- Trainable total (ROAR-L) is ~0.61M params (MaskPredictor 0.10M + Restorer
  0.24M + ReliabilityHead 0.27M); the frozen verifier (3.65M) is never updated.
- PatchGAN discriminator (0.17M) exists only for ROAR-G training and is never
  exported.
- `pair_forward` runs both probes; diagram 1 is the per-probe encoder, diagram 2
  is the pair view.
