.DEFAULT_GOAL := help

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
else
VENV_PY := .venv/bin/python
endif

PYTHON ?= python
PIP := $(PYTHON) -m pip

.PHONY: help setup setup-cpu setup-cuda setup-mlx venv install install-venv install-train install-cpu install-cuda install-mlx install-export install-analysis install-notebooks install-tflite install-edge finetune test lint format manifests preview doctor clean clean-venv

help:
	@echo "eartrust targets"
	@echo "  setup-cuda         full stack + CUDA 12.6 torch (NVIDIA)"
	@echo "  setup-cpu          full stack + CPU torch"
	@echo "  setup-mlx          full stack + MLX (Apple Silicon)"
	@echo "  setup              full stack + generic torch"
	@echo ""
	@echo "  install            project + dev tools into the active Python"
	@echo "  install-cpu        project + CPU torch"
	@echo "  install-cuda       project + CUDA 12.6 torch (NVIDIA)"
	@echo "  install-mlx        project + MLX (Apple Silicon)"
	@echo "  install-train      project + generic torch/timm stack"
	@echo "  install-export     ONNX + ONNX Runtime (conversion side)"
	@echo "  install-analysis   matplotlib, pandas, scikit-learn"
	@echo "  install-notebooks  JupyterLab + ipykernel"
	@echo "  install-tflite     TensorFlow/TFLite conversion stack"
	@echo "  install-edge       ONNX Runtime only (Pi runtime)"
	@echo "  venv               create .venv with PYTHON"
	@echo "  install-venv       install project + dev into .venv"
	@echo "  finetune           fine-tune EdgeFace-S on VGGFace-Ear train identities"
	@echo "  test               run pytest"
	@echo "  lint               run ruff check"
	@echo "  format             run ruff format"
	@echo "  manifests          build manifests (refuses to overwrite)"
	@echo "  preview            render artifacts/pair_preview.png"
	@echo "  doctor             interpreter, pip check, torch/CUDA/mlx status"
	@echo "  clean              remove caches and build artifacts"
	@echo "  clean-venv         delete .venv"
	@echo ""
	@echo "Override the interpreter: make test PYTHON='conda run -n eartrust python'"

setup-cuda:
	$(PIP) install -e ".[dev]"
	$(PIP) install torch torchvision --index-url https://download.pytorch.org/whl/cu126
	$(PIP) install -e ".[train,analysis]"

setup-cpu:
	$(PIP) install -e ".[dev]"
	$(PIP) install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install -e ".[train,analysis]"

setup-mlx:
	$(PIP) install -e ".[dev,mlx,analysis]"

setup:
	$(PIP) install -e ".[dev,train,analysis]"

install:
	$(PIP) install -e ".[dev]"

venv: .venv

.venv:
	$(PYTHON) -m venv .venv

install-venv: .venv
	$(VENV_PY) -m pip install -U pip
	$(VENV_PY) -m pip install -e ".[dev]"

install-train:
	$(PIP) install -e ".[dev,train]"

install-cpu:
	$(PIP) install -e ".[dev]"
	$(PIP) install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install -e ".[train]"

install-cuda:
	$(PIP) install -e ".[dev]"
	$(PIP) install torch torchvision --index-url https://download.pytorch.org/whl/cu126
	$(PIP) install -e ".[train]"

install-mlx:
	$(PIP) install -e ".[dev,mlx]"

install-export:
	$(PIP) install -e ".[dev,export]"

install-analysis:
	$(PIP) install -e ".[dev,analysis]"

install-notebooks:
	$(PIP) install -e ".[dev,notebooks]"

install-tflite:
	$(PIP) install -e ".[dev,tflite]"

install-edge:
	$(PIP) install -e ".[edge]"

finetune:
	$(PYTHON) -m eartrust.train.finetune_verifier --config configs/train/finetune_edgeface_ear.yaml

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests scripts

format:
	$(PYTHON) -m ruff format src tests scripts

manifests:
	$(PYTHON) scripts/build_manifests.py

preview:
	$(PYTHON) scripts/preview_pairs.py --dataset earvn1 --split test --count 6

doctor:
	@$(PYTHON) -c "import platform,sys; print('python', sys.version.split()[0]); print('executable', sys.executable); print('platform', platform.platform())"
	-@$(PYTHON) -m pip check
	@$(PYTHON) -c "import importlib.util as u; print('torch', bool(u.find_spec('torch'))); print('mlx', bool(u.find_spec('mlx'))); print('onnxruntime', bool(u.find_spec('onnxruntime')))"
	@$(PYTHON) -c "import torch; print('cuda', torch.cuda.is_available(), torch.version.cuda); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); torch.zeros(1, device='cuda'); print('cuda alloc ok')" 2>/dev/null || echo "cuda alloc failed"

clean:
	@$(PYTHON) -c "import pathlib,shutil; [shutil.rmtree(p, ignore_errors=True) for p in list(pathlib.Path('.').rglob('__pycache__')) + list(pathlib.Path('.').glob('*.egg-info')) + [pathlib.Path('.pytest_cache'), pathlib.Path('.ruff_cache'), pathlib.Path('build'), pathlib.Path('dist')]]"

clean-venv:
	@$(PYTHON) -c "import shutil; shutil.rmtree('.venv', ignore_errors=True)"
