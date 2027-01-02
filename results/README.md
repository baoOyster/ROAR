# results/

- `runs/` - checkpoints, logs, metrics.json, score CSVs. **Git-ignored** (see
  `.gitignore`): they stay on Drive / the Colab archive; only the summary tables
  below are committed.
- `tables/` - CSV for the numbers going into the report and the paper. **Commit.**
  The `v1.3-ear` tables carry the `_v13` suffix (e.g. `e0_clean_finetuned_v13.csv`,
  `roar_v2_hybrid_telea_v13.csv`, `roar_clean_v13.csv`); `v1.0-ear` tables keep
  the old names.
- figures live elsewhere: **publication figures in `paper/figures/`** (committed,
  used by `paper.tex`), exploratory images in `artifacts/` (git-ignored).

Every row in `tables/` must be traceable to: `configs/exp/<name>.yaml` + git commit +
the `manifests/` used. Without those three, the number is invalid.
