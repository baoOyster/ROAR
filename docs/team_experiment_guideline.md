# Team Experiment Guideline (v1.1)

Version 1.1 (2027-01-02). How to add a new experiment to this repo so the
result can be merged into the paper tables without a rerun of everything else.
Updated to the promoted `v1.3-ear` verifier and the coverage-gate default
(`gate_coverage_tau: 0.01`) used by the v1.19 tables.

## Who does what

- Each team member runs **their own method** with their own config in
  `configs/exp/` and results under `results/runs/<experiment-name>/`.
- The Pi 4B edge benchmark (E5) is owned by the team member who has the
  hardware; the accuracy side of every method is measured locally and merged
  by that benchmark owner.
- Nobody modifies `src/eartrust/eval/`, `src/eartrust/data/occlusion.py`, the
  frozen manifests, or another member's config.

## Non-negotiable constraints

Every new experiment must satisfy all of the following or the numbers cannot
be merged:

1. **Same frozen verifier.** Load EdgeFace-S from
   `baoOyster/eartrust-edgeface-s-ear` with `revision: v1.3-ear`
   (`edgeface_s_gamma_05_ear_v13.pt`). `v1.0-ear` (`edgeface_s_gamma_05_ear.pt`)
   is kept only to reproduce the earlier tables. Do not fine-tune, re-crop, or
   resize the verifier.
2. **Same probe set.** Use the frozen mask bank at
   `data/interim/occlusion_masks/` (4 occlusion types x 3 severities, seed
   42). If you need more cells, generate masks with the same
   `occlusion.py` code and a seed documented in your config; do not invent a
   new masking style for the same cell.
3. **Same metrics stack.** Import from `eartrust.eval.metrics` (EER, TAR at
   FAR 1e-2 and 1e-3, ROC-AUC, identity-cluster bootstrap with 1,000 samples,
   seed 42). Do not reimplement metrics.
4. **Test identities are frozen.** Training and tuning use the train split
   only; validation identities may be used for checkpoint/threshold
   selection. The 60 test identities are evaluated once, after freezing.
5. **One config = one row.** Copy `configs/exp/roar_v2_hybrid_telea_v13.yaml`
   as the template; keep the same field names, the `verifier:` block unchanged,
   and keep `gate_coverage_tau: 0.01` in the `roar:` block (protocol v1.18/v1.19).
6. **Fair comparison metadata.** In `training_config.json` (or the config)
   record: parameter count, training hours, GPU type, and dataset size used.
   A method that wins only because it trained 10x longer will be flagged in
   the paper.

## Output contract

Every experiment must emit, under `results/runs/<experiment-name>/`:

```text
metrics.json          # schema: see results/runs/roar_v1_hybrid_telea/metrics.json
scores_<cell>_<variant>.csv   # pair_id,label,identity_a,identity_b,score
```

The runner must also write `results/tables/<experiment-name>.csv` with one row
per (variant, cell) plus a MACRO row. If your method needs extra fields in
metrics.json (for example, latency on your machine), add a top-level key; do
not change existing keys.

## What each member should NOT do

- Do not push to `main` without review; open a branch `exp/<your-name>-<topic>`
  and let the owner merge.
- Do not commit anything under `data/`, `results/runs/`, or
  `artifacts/` (git-ignored by design).
- Do not upload raw dataset images or the phone-captured ear set anywhere
  (privacy and dataset licences).
- Do not change `docs/protocol.md` version without the owner's sign-off.

## Merging results into the paper

1. Owner collects each member's `metrics.json` (macro + per-cell) and
   `results/tables/*.csv`.
2. Owner re-verifies: verifier revision tag (`v1.3-ear`), mask-bank seed,
   bootstrap seed, `gate_coverage_tau` (0.01), and counts (`n_pairs == 6000`,
   `n_genuine == 3000` per cell).
3. Owner builds the merged comparison table; any cell that cannot be traced
   back to a commit hash + config hash is excluded.
4. The narrative (which method is "main") is decided by the numbers, not by
   who ran what. Both outcomes are publishable; the ablation decides.

## Pi 4B benchmark note

The edge benchmark (E5) measures latency/RAM on the Pi only; the accuracy
side comes from the local table above. Pipelines that cannot be exported to
ONNX Runtime INT8 stay out of the Pareto table (reported separately in the
text).

## Contacts and escalation

Protocol questions or a blocker that stops the pipeline: raise it in the team
chat with the exact error and the config used. Do not silently "fix" shared
code to unblock yourself; a one-line change in `eval/` can invalidate every
table in the paper.
