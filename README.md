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
│  ├─ train/       # train_roar, finetune_verifier (plus baseline_vgg16)
│  ├─ eval/        # metrics (EER/TAR/ROC-AUC), run_e0/e1/inpaint/roar, clean control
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
rerun. The zero-shot verifier failed E0 (45.9% EER). The promoted frozen
verifier is **`v1.3-ear`** (EdgeFace-S fine-tuned on 1,274 pooled train
identities: VGGFace-Ear 510 + EarVN1.0 114 + UERC 2023 web corpus 650; 20
epochs max, early stopping patience 4). E0 test EER **11.83%** (95% CI
9.88-14.05%, ROC-AUC 0.9485), gate passed. The previous `v1.0-ear`
(510 identities, 13.98% EER) is retained for the earlier tables.

## Headline results (protocol v1.19)

| Condition | Test metric (VGGFace-Ear) |
|---|---|
| E0 clean (`v1.3-ear`) | EER **11.83%** (95% CI 9.88-14.05), ROC-AUC 0.9485 |
| E1 occluded, no restoration (12-cell macro) | EER 25.81% |
| E2 Telea inpaint (macro) | EER 23.27% |
| ROAR v2 (Telea hybrid) restored / gated (macro) | EER **19.04%** (paired CI < 0 in 12/12 cells) |
| ROAR v2 clean-probe control (coverage gate, tau 0.01) | EER 11.85% (99.4% of clean probes bypass) |
| EarVN1.0 external (E1 -> ROAR restored, macro; v1 Telea stack) | 28.65% -> 24.11% |
| Edge benchmark (E5) | pending (no Pi 4B numbers yet) |

Numbers come from `results/tables/*_v13.csv` (see `docs/protocol.md` v1.19).

## Experiment order (v1.3-ear configs)

| ID | Contents | Config |
|---|---|---|
| E0 | clean verification baseline (zero-shot `e0_clean.yaml`; `v1.0-ear` `e0_clean_finetuned.yaml`; promoted `v1.3-ear` `e0_clean_finetuned_v13.yaml`) | `configs/exp/e0_clean_finetuned_v13.yaml` |
| E0 capacity ref | EdgeFace-Base `v1.4-ear` (18.23M, 5x params) — **abandoned** (val 0.1152 vs 0.1131; no E0, not in paper; protocol v1.21) | `configs/exp/e0_clean_finetuned_v14.yaml` (unused) |
| E1 | masked probes, no restoration | `configs/exp/e1_masked_v13.yaml` |
| E2 | generic Telea inpaint, then verification | `configs/exp/e2_inpaint_v13.yaml` |
| E3 | fixed score fusion grid (from ROAR scores) | `configs/exp/e3_e4_v2_v13.yaml` |
| E4 | rule-based severity gate (from ROAR scores) | `configs/exp/e3_e4_v2_v13.yaml` |
| ROAR v1–v4 | mask-guided restoration stacks | `configs/exp/roar_v{1,2,3,4}_*_v13.yaml` |
| clean control | all ROAR stacks on clean probes | `configs/exp/roar_v*_v13.yaml` (via `scripts/eval_roar_clean.py`) |
| E5 | INT8 benchmark on Pi 4B | not yet measured |

E1 is the reference point: if restoration does not beat E1 with statistical
significance, that conclusion is itself the research result.
