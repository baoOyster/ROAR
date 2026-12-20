# Team Task Assignments

Version 1.1 (2026-12-20). Concrete task split for the three-person team.
Completed work is recorded in `results/` and the paper — this board lists only
open work. Complements `docs/team_experiment_guideline.md` (the non-negotiable
experiment contract) — read that first before starting any task below.

## Task board

| ID | Task | Owner | Output |
|---|---|---|---|
| T3 | New method on the shared protocol (e.g. LaMa or diffusion inpainting) | Yen | branch `exp/yen-<topic>` |
| T4 | E0 baseline x EarVN1.0 (verifier generalization) | Phuc | `configs/exp/e0_clean_earvn.yaml` + run directory; the E1 config `configs/exp/e1_masked_earvn.yaml` already exists |
| T5 | AWE-W segmentation dataset download + license + stats | Phuc | `data/raw/awe_seg/` populated, `data/README.md` updated |
| T6 | Phone capture protocol doc for `rpi_capture` | Phuc | `docs/capture_protocol.md` |
| T7 | E5: Pi 4B benchmark (INT8 + FP32, p50/p95, RAM, throttle) | Bao | `benchmark_int8.json`, `benchmark_fp32.json` |
| T8 | Pareto accuracy-latency table | Bao | `results/tables/e5_pareto.csv` + paper section |
| T9 | Merge teammate PRs into final tables | Bao | `results/tables/*.csv` merged |
| T10 | Paper: External Validation section with the EarVN numbers | Bao | `paper/paper.tex` |
| T11 | Paper: final proofread (spelling, style, IEEE format) | Bao | clean `paper.tex` |
| T12 | Fig. 1 architecture PDF (publication-grade, from `docs/ARCHITECTURE.md`) | Bao | `paper/figures/architecture.pdf` |

## T3 — Yen: new method (detailed)

Goal: add one or two comparison rows to the main results table.

1. Pick a restoration/robustness method that is NOT ROAR (suggestions: LaMa
   pretrained, CodeFormer/DifFace blind restore, RePaint diffusion with the
   shared mask bank). Pretrained public checkpoints preferred — no training
   needed for the first version.
2. Copy `configs/exp/teammate_template.yaml` to
   `configs/exp/<your-method>.yaml`; only change the `method:` block and
   output paths. Keep `verifier:`, `occlusion:`, `metrics:` blocks unchanged.
3. Evaluate on the 12 occlusion cells of the primary VGGFace-Ear test split
   using the shared mask bank, frozen verifier `v1.0-ear`, and
   `eartrust.eval.metrics`. Optionally repeat on EarVN1.0 (T4 configs show
   how to point at the EarVN manifests).
4. Emit `results/runs/<exp>/metrics.json` (same schema as
   `results/runs/roar_v1_hybrid_telea/metrics.json`), per-cell scores CSV, and
   `results/tables/<exp>.csv` with a MACRO row.
5. Record `train_hours`, `gpu_type`, and parameter count in the config or
   metrics (fair-comparison metadata).
6. Open a branch `exp/yen-<topic>` and a PR; do not push main.
7. Write 2-3 sentences of Related Work for the paper describing the chosen
   method and how it differs from ROAR.

Time estimate: 1-2 days for a pretrained-model baseline.

## T4-T6 — Phuc: baselines, data, capture prep (detailed)

T4 (about 1 hour, inference only):

1. Create `configs/exp/e0_clean_earvn.yaml` (copy
   `configs/exp/e0_clean_finetuned.yaml`, change `split_manifest`,
   `val_pairs`, and `test_pairs` to the EarVN manifests and the
   `output.*` paths; keep every other block identical) and run it.
2. `configs/exp/e1_masked_earvn.yaml` already exists and is committed —
   run it as-is.
3. Report macro EER, per-cell EER, and paired deltas in the standard output
   schema.

T5 (half a day):

1. Request/download AWE-W (AWE for Segmentation) via the official form,
   place it under `data/raw/awe_seg/` preserving the original structure.
2. Verify the license permits research use; add the license summary to
   `data/README.md` next to the other dataset entries.
3. Generate dataset stats (image count, identity count, mask coverage) with
   `scripts/build_manifests.py --help` conventions or a small one-off script;
   do not modify frozen manifests.

T6 (half a day):

1. Write `docs/capture_protocol.md`: capture app, subject distance, ear-side
   policy, lighting, consent form text, and file naming for the Pi 4B
   `rpi_capture/` set.
2. The captured data is biometric and will not be committed; the doc only
   defines the protocol.

## Ownership rules (from the guideline, repeated here)

- The frozen verifier (`v1.0-ear`), mask bank (seed 42), metrics stack
  (bootstrap 1000, seed 42), and test identities are shared infrastructure.
  Nobody modifies them.
- Each member owns their config, their branch, their results directory.
- `main` is protected: PRs only, reviewed by Bao.
- Bao merges all numbers into the final paper tables after each PR lands.

## Current results snapshot (for orientation, not for editing)

- VGGFace-Ear: E1 27.65% -> ROAR restored 22.11% (paired CI excludes 0 in
  12/12 cells).
- EarVN1.0: E1 36.87% -> ROAR restored 33.20% (10/12 cells significant,
  mean paired delta -3.68 points).
- External validation shows the same gain pattern scaled down by domain gap.
