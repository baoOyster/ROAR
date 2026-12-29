# Human Ear Biometric Verification under Occlusion (Edge AI Track)

Student research project 2026-2027, CMC University.

**Research question:** Can identity-preserving, reliability-aware restoration improve ear
verification under occlusion, and can the resulting pipeline run on an edge device
(Raspberry Pi 4B, CPU-only, no NPU)?

**Planned contributions:** ROAR (mask-guided identity-preserving restoration +
reliability-aware fusion/gate) -> component ablations against E0-E4 baselines ->
external validation on EarVN1.0 -> accuracy-latency Pareto evaluation on real hardware.

## Proposed architecture

ROAR couples the frozen ear verifier with a small trainable restoration stack
(`src/eartrust/models/roar.py`, `configs/model/roar.yaml`). See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full architecture
diagrams (inference, pair scoring, training, and edge export paths).

## Layout

```
.
├─ configs/
│  ├─ data/        # per-dataset readers: paths, crop, normalization
│  ├─ model/       # backbone (EdgeFace/MobileFaceNet), generator, gate
│  └─ exp/         # 1 file = 1 experiment = 1 row in the results table
├─ manifests/      # immutable splits (CSV). Commit. Never regenerate randomly.
├─ data/           # git-ignored - see data/README.md
├─ src/eartrust/
│  ├─ paths.py     # data root via EARTRUST_DATA
│  ├─ data/        # readers, splits, occlusion (synthetic masking), transforms
│  ├─ models/      # EdgeFace wrapper, ROAR mask predictor/restorer, reliability head
│  ├─ train/       # train_seg, train_verifier, train_gan
│  ├─ eval/        # protocol, metrics (EER/TAR/ROC-AUC), per-occlusion-level report
│  └─ edge/        # export, quantize (QAT/PTQ), benchmark running ON the Pi
├─ scripts/        # thin CLI entrypoints, call into src/
├─ tests/          # tests for metrics, splits, mask compositing
├─ notebooks/      # exploration only. Logic must not live here.
├─ results/        # tables/ committed, runs/ ignored
├─ docs/           # protocol.md, labeling guideline, meeting notes
└─ paper/          # manuscript
```

## Five rules

1. **`data/` never goes into git.** `manifests/` must go into git - immutable splits
   are what makes numbers comparable. This project uses automatic manifests (built
   from dataset detection CSVs) and no manual labels; if a manual labeling step
   appears later, those labels become the most expensive asset and must be committed
   immediately.
2. **1 config = 1 row in the results table.** Run directories are
   `results/runs/<exp>/<git-sha>-<config-hash>/`. A number that cannot be traced back
   to its config is worthless.
3. **Eval is a library, not a notebook.** `eartrust.eval.protocol` must run for every
   (backbone, dataset, occlusion) triple.
4. **Never hardcode paths or environment names.** Windows, Linux, macOS, and
   Raspberry Pi all use `EARTRUST_DATA`; do not commit personal absolute paths or
   conda environment names.
5. **The edge benchmark is a first-class entrypoint**, runs *on* the Pi, emits JSON;
   copy it back to `results/tables/`. Measure p50/p95 after 5-10 minutes of continuous
   load (a Pi 4 throttles at ~80-82 C; the first measurement always looks better than
   sustained numbers).

## Getting started

Requires **Python 3.11+** (3.11/3.12 tested; Raspberry Pi OS Bookworm ships 3.11).
Core dependencies are numpy, pillow, and pyyaml. Training, MLX, ONNX, TFLite,
analysis, and notebook stacks are optional extras in `pyproject.toml`.

The Makefile uses the active `python`, so conda and venv are both supported and
no environment name is hardcoded.

| Environment | Setup |
|---|---|
| Active conda/venv + NVIDIA GPU (CUDA 12.6) | `make setup-cuda` |
| Active conda/venv, CPU only | `make setup-cpu` |
| Apple Silicon (MLX) | `make setup-mlx` |
| Generic/default torch | `make setup` |

`make setup-*` installs base + dev + analysis plus the platform training stack
(torch for `setup-cpu`/`setup-cuda`/`setup`, MLX for `setup-mlx`) in one
command. Granular `install-*` targets are available in `make help` for partial
installs.

```bash
# conda (any environment name; "eartrust" is only an example)
conda create -n eartrust python=3.11 -y
conda activate eartrust
make setup-cuda            # or setup-cpu / setup-mlx / setup

# venv (Unix)
python -m venv .venv && source .venv/bin/activate
make setup-cuda

# venv (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
make setup-cuda

# Apple Silicon
make setup-mlx

# verify the interpreter and installed stack
make doctor

# data and manifests
export EARTRUST_DATA=$PWD/data
# Windows PowerShell
$env:EARTRUST_DATA = (Join-Path (Get-Location) "data")

make manifests
make preview
make test
```

For a venv with another path, activate it and run the same `make setup-*`
target; the Makefile follows the active interpreter. To point at an interpreter
without activating it:

```bash
make test PYTHON="conda run -n eartrust python"
make test PYTHON=".venv/Scripts/python.exe"   # Windows
make test PYTHON=".venv/bin/python"           # Unix
```

The manifests are frozen: `make manifests` refuses to overwrite existing files;
use `--force` only for a deliberate protocol version change. MLX is a separate
backend: installing the extra does not make PyTorch training code run on MLX.

ONNX export is intentionally separate: `make install-export` installs
`onnx`/`onnxruntime`, which pin protobuf independently and can conflict with a
shared environment. Use a dedicated environment for export if needed.
`make install-notebooks` adds local Jupyter, and `make install-tflite` adds the
TFLite conversion route. On the Pi, `make install-edge` installs only ONNX
Runtime. For a venv, activate it first and use the same optional targets.

## Adding a teammate experiment

See [`docs/team_experiment_guideline.md`](docs/team_experiment_guideline.md)
for the non-negotiable contract (frozen verifier tag, shared mask bank, metrics
seed, output schema) and copy
[`configs/exp/teammate_template.yaml`](configs/exp/teammate_template.yaml) as
the starting config. Only the Pi 4B benchmark (E5) runs on the Pi; every other
experiment is evaluated locally and merged into the paper tables by the
benchmark owner.

## Fine-tuning the ear verifier

See [`docs/finetune_edgeface_ear.md`](docs/finetune_edgeface_ear.md) for the
EdgeFace-S ear adaptation workflow, Colab/Drive setup, checkpoint upload, and E0
rerun. The zero-shot verifier failed E0 (45.9% EER); the fine-tuned verifier
(`v1.0-ear`) passed the gate (13.98% EER, 95% CI 11.25-16.81%) and is frozen
for E1/ROAR runs.

## Planned experiment order

| ID | Contents | Config |
|---|---|---|
| E0 | verification baseline on clean images | `configs/exp/e0_clean.yaml` |
| E1 | baseline on masked images (no restoration) | `configs/exp/e1_masked.yaml` |
| E2 | fixed restoration, then verification | `configs/exp/e2_restore.yaml` |
| E3 | fixed score fusion (original + restored) | `configs/exp/e3_fusion.yaml` |
| E4 | gate baseline without learned reliability weights | `configs/exp/e4_gate.yaml` |
| ROAR | mask-guided identity-preserving restoration + reliability fusion/gate | `configs/model/roar.yaml` |
| E5 | INT8 benchmark on Pi 4B | `configs/exp/e5_edge.yaml` |

E1 is the reference point: if restoration does not beat E1 with statistical
significance, that conclusion is itself the research result.
