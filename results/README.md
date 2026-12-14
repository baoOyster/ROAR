# results/

- `runs/` - checkpoints, logs, tensorboard. **Git-ignored**, disposable.
- `tables/` - CSV/LaTeX for the numbers going into the report and the paper. **Commit.**
- `figures/` - publication figures. Regenerated from `tables/` + scripts, but committed
  for comparison.

Every row in `tables/` must be traceable to: `configs/exp/<name>.yaml` + git commit +
the `manifests/` used. Without those three, the number is invalid.
