# ROAR Architecture

Source of truth: `src/eartrust/models/roar.py` + `configs/model/roar.yaml`.
All module sizes are actual parameter counts of the frozen checkpoints
(`v1.0-ear` verifier, `v1.1-roar-telea` pipeline).

## 1. Single-probe inference path (one side of a pair)

Primary method per the results table is the **restored path**: score pairs from
the restored embeddings only. The ReliabilityHead branch is drawn dashed because
it is an evaluated ablation (learned fusion 23.13% EER vs restored-only
22.11%); it is NOT exported to ONNX.

```mermaid
flowchart TB
    X["probe x<br/>112x112x3, [0,1]"]:::io

    subgraph restoration["Trainable restoration (0.35M)"]
        P["MaskPredictor<br/>0.10M"]:::trainable
        M["soft mask<br/>112x112x1"]:::tensor
        RHO["severity rho<br/>(scalar)"]:::tensor
        R["MaskGuidedRestorer (U-Net)<br/>0.24M"]:::trainable
    end

    XR["restored probe<br/>112x112x3"]:::tensor
    V["EdgeFace-S verifier<br/>3.65M, frozen"]:::frozen
    E["embedding (512d, L2-normed)"]:::tensor

    X --> P
    P --> M
    P --> RHO
    X --> R
    M --> R
    R --> XR
    XR --> V
    E --> SCORE["s_r = cos(e_a, e_b)<br/>restored-path score"]:::score
    RHO -.-> H
    X -.-> VO["verifier on original probe"]:::frozen
    X -.-> H

    subgraph ablation["ReliabilityHead branch (0.27M) — ablation only, never exported"]
        H["ReliabilityHead"]:::optional
        W["weights w_o, w_r"]:::optional
        GATE["gate g"]:::optional
    end

    SCORE -.-> H
    VO -.-> Eo["e_o"]:::optional
    E -.-> Er["e_r"]:::optional
    H --> W
    H --> GATE
    W -.-> F["fused s = w_o s_o + w_r s_r"]:::optional
    GATE -.-> FB["g < tau: fall back / reject"]:::optional

    classDef io fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef trainable fill:#dcfce7,stroke:#15803d,color:#111827
    classDef frozen fill:#f1f5f9,stroke:#475569,color:#111827
    classDef tensor fill:#fef9c3,stroke:#a16207,color:#111827
    classDef score fill:#ede9fe,stroke:#6d28d9,color:#111827
    classDef optional fill:#fee2e2,stroke:#b91c1c,color:#111827
```

## 2. Pair scoring (what `pair_forward` actually runs)

Both sides of a pair go through the same stack. The gate input uses
`severity_a`, `severity_b` scalars plus both score streams.

```mermaid
flowchart LR
    subgraph sideA["Probe A"]
        direction TB
        A1["x_a"]:::io --> A2["restoration stack"]:::trainable
        A2 --> A3["e_r(a)"]:::tensor
        A1 -.-> A4["e_o(a)"]:::optional
    end
    subgraph sideB["Probe B"]
        direction TB
        B1["x_b"]:::io --> B2["restoration stack"]:::trainable
        B2 --> B3["e_r(b)"]:::tensor
        B1 -.-> B4["e_o(b)"]:::optional
    end
    A3 --> S["s_r = cos(e_r(a), e_r(b))"]:::score
    B3 --> S
    A4 -.-> SO["s_o = cos(e_o(a), e_o(b))"]:::optional
    B4 -.-> SO
    S --> OUT["pair decision: genuine if s_r &gt;= tau"]:::score
    A3 -.-> H["ReliabilityHead + fused s (ablation)"]:::optional
    B3 -.-> H
    S -.-> H
    SO -.-> H
    H --> OUT

    classDef io fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef trainable fill:#dcfce7,stroke:#15803d,color:#111827
    classDef tensor fill:#fef9c3,stroke:#a16207,color:#111827
    classDef score fill:#ede9fe,stroke:#6d28d9,color:#111827
    classDef optional fill:#fee2e2,stroke:#b91c1c,color:#111827
```

## 3. Training graph (two stages, never exported)

```mermaid
flowchart TB
    subgraph stage1["Stage 1 - mask predictor + restorer"]
        direction TB
        T1X["occluded probe<br/>(telea prefill + mask)"]:::io --> T1M["MaskPredictor"]:::trainable
        T1M --> T1R["Restorer"]:::trainable
        T1R --> T1XHAT["restored"]:::tensor
        T1XHAT --> T1V["frozen verifier"]:::frozen
        T1V --> T1E["clean embedding (detached)"]:::frozen
        T1E --> T1L["identity loss + visible L1<br/>+ mask BCE + severity L1"]:::loss
        T1XHAT --> T1L
        T1X --> T1L
    end

    subgraph stage2["Stage 2 - reliability head (restoration frozen)"]
        direction TB
        T2S1["s_o, s_r + severities"]:::tensor --> T2H["ReliabilityHead"]:::trainable
        T2H --> T2F["fused score"]:::tensor
        T2F --> T2L["pairwise ranking loss<br/>genuine &gt; impostor + margin"]:::loss
    end

    classDef io fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef trainable fill:#dcfce7,stroke:#15803d,color:#111827
    classDef frozen fill:#f1f5f9,stroke:#475569,color:#111827
    classDef tensor fill:#fef9c3,stroke:#a16207,color:#111827
    classDef loss fill:#ffedd5,stroke:#c2410c,color:#111827
    classDef optional fill:#fee2e2,stroke:#b91c1c,color:#111827
```

## 4. Edge export path (what actually runs on the Pi)

```mermaid
flowchart LR
    CKPT["roar_v1_telea.pt<br/>(HF tag v1.1-roar-telea)"]:::artifact
    EXPORT["export_restored_path()<br/>torch.onnx.trace<br/>opset 17"]:::edge
    FP32["roar_fp32.onnx<br/>1.6 MB"]:::edge
    PTQ["quantize.py<br/>static INT8, 100 calib images"]:::edge
    INT8["roar_int8.onnx<br/>0.5 MB"]:::edge
    PI["Pi 4B benchmark<br/>p50/p95, RAM, throttle"]:::edge
    CKPT --> EXPORT --> FP32 --> PTQ --> INT8 --> PI

    classDef artifact fill:#e0e7ff,stroke:#4338ca,color:#111827
    classDef edge fill:#dcfce7,stroke:#15803d,color:#111827
```

## Notes

- `pair_forward` runs both probes; diagrams 1-2 show the per-side view and the
  pair view respectively.
- Trainable total (ROAR-L) is ~0.61M params; the frozen verifier (3.65M) is
  never updated. PatchGAN discriminator (0.17M) exists only for ROAR-G training
  and is never exported.
- The exported ONNX contains the restored path only: probe in
  `[-1,1]` (telea-prefilled), embedding out (512d, L2-normalized). ReliabilityHead
  is not in the graph.
