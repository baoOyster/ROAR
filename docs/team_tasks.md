# Team Task Assignments

Version 1.2 (2027-01-02). Concrete task split for the three-person team.
Current verifier: `v1.3-ear`; current ROAR stack: v2 (Telea hybrid) + coverage
gate (protocol v1.19).
Completed work is recorded in `results/` and the paper — this board lists only
open work. Complements `docs/team_experiment_guideline.md` (the non-negotiable
experiment contract) — read that first before starting any task below.

## Task board

| ID | Task | Owner | Output |
|---|---|---|---|
| T3 | New method on the shared protocol (e.g. LaMa or diffusion inpainting) | Yen | branch `exp/yen-<topic>` |
| T4 | E0 baseline x EarVN1.0 (verifier generalization) | Phuc | `configs/exp/e0_clean_earvn.yaml` + run directory; the E1 config `configs/exp/e1_masked_earvn.yaml` already exists |
| T5 | AWE-Full segmentation dataset request + license + stats (Bao requests; Phuc takes over once access is granted) | Bao → Phuc | `data/raw/awe_seg/` populated, `data/README.md` updated |
| T6 | Phone capture protocol doc for `rpi_capture` | Phuc | `docs/capture_protocol.md` |
| T7 | E5: Pi 4B benchmark (INT8 + FP32, p50/p95, RAM, throttle) | Bao only (Pi owner; benchmark runs must come from one machine) | `benchmark_int8.json`, `benchmark_fp32.json` |
| T8 | Pareto accuracy-latency table | whole team | `results/tables/e5_pareto.csv` + paper section |
| T9 | Merge teammate PRs into final tables | whole team | `results/tables/*.csv` merged |
| T10 | Paper: External Validation section with the EarVN numbers | whole team | `paper/paper.tex` |
| T11 | Paper: final proofread (spelling, style, IEEE format) | whole team | clean `paper.tex` |
| T12 | Fig. 1 architecture PDF (publication-grade, from `docs/ARCHITECTURE.md`) | whole team | `paper/figures/architecture.pdf` |

## Paper collaboration (T10-T11)

The paper is edited jointly. Add every teammate as a **collaborator** on the
GitHub repo (`baoOyster/ROAR`, Settings → Collaborators) and as **writer** on
the Hugging Face model repo if they need to contribute results there.

Two working modes:

1. **Branch + PR (default).** Everyone edits `paper/paper.tex` and
   `docs/*.md` on their own branch (`docs/<name>-<topic>`), opens a PR, and
   any other member reviews. This keeps one authoritative copy with history.
2. **Direct push to main is allowed for paper/docs edits only** — for small
   fixes (typo, wording, citation), a PR per comma is overhead. Rules:
   - results tables, configs, and code still go through PRs;
   - never rebase someone else's in-flight edits — pull before pushing;
   - commit messages describe the section, e.g. "paper: tighten abstract".

Splitting by section avoids collisions:

| Section | Suggested first editor | Others review |
|---|---|---|
| Abstract, Introduction | Bao | everyone |
| Related Work | Bao (owner of related_work.csv) | Yen, Phuc |
| Proposed Method | Bao | everyone |
| Experimental Setup | Phuc (datasets/protocol doc) | Bao |
| Results (E0-E4, ROAR) | Bao | everyone |
| External Validation | whoever has the EarVN numbers | everyone |
| Edge Benchmark + Pareto | Bao (Pi owner) | everyone |
| Limitations, Ethics, Conclusion | rotate: Phuc first draft | everyone |

LaTeX build needs `pdflatex` + `bibtex`; `paper/paper.pdf` is committed after
each edit so members without LaTeX can still read the latest.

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
   using the shared mask bank, frozen verifier `v1.3-ear`, and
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
2. `configs/exp/e1_masked_earvn_v13.yaml` already exists and is committed —
   run it as-is (`e1_masked_earvn.yaml` is the earlier `v1.0-ear` version).
3. Report macro EER, per-cell EER, and paired deltas in the standard output
   schema.

T5 (Bao: submit request; Phuc: stats after access):

1. **Bao**: submit the access request for **AWE-Full** (segmentation masks
   for the original AWE images) using the joint AWE dataset agreement PDF
   from awe.fri.uni-lj.si, addressed to ziga.emersic@fri.uni-lj.si with
   subject "AWE Request: AWE-Full Dataset". Wait for the download link.
2. **Phuc (after access is granted)**: place the archive under
   `data/raw/awe_seg/` preserving the original structure.
3. Verify the license permits research use; add the license summary to
   `data/README.md` next to the other dataset entries.
4. Generate dataset stats (image count, identity count, mask coverage) with
   `scripts/build_manifests.py --help` conventions or a small one-off script;
   do not modify frozen manifests.

T6 (half a day):

1. Write `docs/capture_protocol.md`: capture app, subject distance, ear-side
   policy, lighting, consent form text, and file naming for the Pi 4B
   `rpi_capture/` set.
2. The captured data is biometric and will not be committed; the doc only
   defines the protocol.

## Ownership rules (from the guideline, repeated here)

- The frozen verifier (`v1.3-ear`), mask bank (seed 42), metrics stack
  (bootstrap 1000, seed 42), coverage-gate `tau` (0.01), and test identities
  are shared infrastructure. Nobody modifies them.
- Each member owns their config, their branch, their results directory.
- `main` accepts direct pushes for paper/docs edits; results tables,
  configs, and code still go through PRs (any teammate can review).
- Numbers from experiment PRs are merged into the final paper tables by the
  person finishing that task; Bao does the final assembly pass.

## Current results snapshot (for orientation, not for editing)

All numbers below are `v1.3-ear` (protocol v1.19; `results/tables/*_v13.csv`).

- VGGFace-Ear clean E0: test EER 11.83% (95% CI 9.88-14.05%), ROC-AUC 0.9485.
- VGGFace-Ear occluded (12-cell macro): E1 25.81% -> E2 Telea 23.27% ->
  ROAR v2 (Telea hybrid) restored 19.04% (paired CI excludes 0 in 12/12 cells).
  v1 black 23.92%, v3 adversarial 19.89%, v4 retrained head 19.89% (fused 19.92%).
- Clean-probe control with the coverage gate (tau 0.01): v2 gated 11.85%
  (99.4% of clean probes bypass; E0 11.83%); v1 fails (45.5% bypass, 12.48%).
  Occluded bypass fraction 0.000 in all cells.
- EarVN1.0 external (Telea-prefilled v1 stack, `roar_v1_telea.pt`): E1 28.65%
  -> ROAR restored 24.11% (9/12 cells significant at 95% paired CI). Rerunning
  the external table with the final v2 stack is pending.
- External validation shows the same gain pattern scaled down by domain gap.
