# results/

- `runs/` - checkpoints, logs, metrics.json, score CSVs. **Git-ignored** for bulky
  artifacts (checkpoints), **committed** for metrics.json and per-cell score CSVs
  that the paper tables cite.
- `tables/` - CSV/LaTeX for the numbers going into the report and the paper. **Commit.**
- figures live elsewhere: **publication figures in `paper/figures/`** (committed,
  used by `paper.tex`), exploratory images in `artifacts/` (git-ignored).

Every row in `tables/` must be traceable to: `configs/exp/<name>.yaml` + git commit +
the `manifests/` used. Without those three, the number is invalid.
