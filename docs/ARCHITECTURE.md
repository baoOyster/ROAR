# ROAR Architecture

Source of truth: `src/eartrust/models/roar.py` + `configs/model/roar.yaml`.
All module sizes are actual parameter counts of the frozen checkpoints
(`v1.3-ear` verifier, `v2` Telea-hybrid ROAR stack, `roar_v2_telea.pt`).

ROAR is a small trainable restoration stack wrapped around a frozen ear
verifier. One probe goes through: mask prediction -> mask-guided U-Net
restoration -> frozen embedding. Two probes are compared by cosine similarity
of their restored embeddings.

The deployed method per the results table is the **restored path plus the
coverage gate** (v1.18): a probe whose predicted mask covers less than 1% of
the image (`mean(mask > 0.5) < 0.01`) bypasses the restorer and is scored with
the original embedding, which keeps clean probes at the E0 level (clean control
11.85% EER for v2 vs 11.83% original, 99.4% of probes bypass). The
`ReliabilityHead` branch is an evaluated ablation (v4 retrained head: fused
19.92% EER vs restored-only 19.89% macro) and is NOT exported to ONNX.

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
`ReliabilityHead` ablation only.

### 2.1 Coverage gate (deployed decision)

The mask predictor runs on the (Telea-prefilled) probe and produces the soft
mask `M`. Its coverage `c = mean(M > 0.5)` decides which score is used:

```mermaid
flowchart TD
    P["Probe x (Telea-prefilled)"] --> MP["MaskPredictor → soft mask M"]
    MP --> C["coverage c = mean(M > 0.5)"]
    C --> Q{"c >= τ_coverage ?"}
    Q -->|"no — clean probe"| SO["s_o = cos(e_o(a), e_o(b))<br/>restorer bypassed"]
    Q -->|"yes — occluded probe"| SR["s_r = cos(e_r(a), e_r(b))"]
    SO --> D["genuine if s >= τ_eer"]
    SR --> D
```

`τ_coverage = 0.01` was chosen from the clean-probe control (all v2/v3/v4
clean probes have coverage 0.025-0.039%) and validated on the 12 occlusion
cells (bypass fraction 0.000; gated == restored). The v1 stack (older mask
predictor, mean clean coverage 2.70%) fails the clean control: 45.5% bypass,
gated 12.48% vs 11.83% original; v1 is a negative-result baseline only.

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

Learned fusion was evaluated and does not beat the restored-only score (v4
retrained head: fused 19.92% vs restored 19.89% macro EER; v1-v3 checkpoints
have an untrained head, protocol v1.14). Only the restored path plus the
coverage gate is exported and benchmarked.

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
    Xr --> L4["Adversarial loss (v3 only)<br/>via PatchGAN discriminator (0.17M)"]
    L1 --> L["Total restoration loss"]
     L2 --> L
     L2b --> L
    L3 --> L
    L4 --> L
```

`configs/train/roar_v3_telea.yaml` adds to the stage-1 recipe: weighted
per-sample cell sampling (`occlusion.spec_weights`, severity-0.5 cells x3,
severity-0.3 x1.5), masked L1 at 0.3, adversarial (v3), and 36 epochs.

### Stage 2 — ReliabilityHead (restoration frozen, ablation only)

```mermaid
flowchart TD
    O["Original branch<br/>s_o = cos(e_o(a), e_o(b))"] --> H["ReliabilityHead"]
    R["Restored branch<br/>s_r = cos(e_r(a), e_r(b))"] --> H
    S["Severities<br/>ρ_a, ρ_b"] --> H
    H --> F["w_o, w_r = softmax → s = w_o·s_o + w_r·s_r<br/>+ gate logit z"]
    F --> L["Pairwise ranking / BCE loss<br/>(genuine vs impostor pairs)"]
```

Before v1.14 both branches received the same score tensor, so `w_o·s + w_r·s =
s` made the loss independent of the head weights; the stage-2 objective now
feeds the original and restored branch scores separately
(regression tests in `tests/test_roar_checkpoint.py`). Even so the retrained
head (v4) does not beat the restored score; the gate logit is not used by the
deployed path (the deployed gate is the coverage gate, section 2.1).

## 5. Edge export path (what actually runs on the Pi)

```mermaid
flowchart LR
    CKPT["roar_v2_telea.pt<br/>(deployed v2 stack)"] --> EXPORT["export_restored_path()<br/>torch.onnx.trace, opset 17"]
    EXPORT --> FP32["roar_fp32.onnx<br/>~1.6 MB"]
    FP32 --> PTQ["quantize.py<br/>PTQ INT8, 500 calibration images"]
    PTQ --> INT8["roar_int8.onnx<br/>~0.5 MB"]
    INT8 --> PI["Pi 4B benchmark (E5)<br/>p50/p95, RAM, throttle — pending"]
```

The coverage gate runs on the mask predictor's output inside the exported
graph's mask head; E5 numbers are not yet measured.

## Notes

- The exported ONNX contains the restored path only. Input: probe
  `(B, 3, 112, 112)`, float32 in `[0, 1]`, already Telea-prefilled. Output:
  embedding `(B, 512)`, L2-normalized. The verifier wrapper does the
  `[0,1] -> [-1,1]` rescale inside the exported graph.
- The verifier inside the graph is `v1.3-ear`
  (`edgeface_s_gamma_05_ear_v13.pt` @ tag `v1.3-ear`).
- Trainable total of the stack is ~0.61M params (MaskPredictor 0.10M + Restorer
  0.24M + ReliabilityHead 0.27M); the frozen verifier (3.65M) is never updated.
- PatchGAN discriminator (0.17M) exists only for v3 training and is never
  exported.
- `pair_forward` runs both probes; diagram 1 is the per-probe encoder, diagram 2
  is the pair view.
