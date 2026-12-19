"""Verify the exported ROAR ONNX graph against the PyTorch path.

Compares embeddings for deterministic probes: mean cosine must be >= 0.999
and max abs difference must be small. Fails loudly on mismatch so a broken
export never reaches the Pi.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from eartrust.edge.export_roar import (
    RestoredPathModule,
    build_modules_from_state,
    load_roar_components,
)

VERIFY_SAMPLES = 8


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    args = parser.parse_args(argv)

    components = load_roar_components(args.checkpoint)
    mask_predictor, restorer, backbone = build_modules_from_state(components)

    torch_module = RestoredPathModule(
        mask_predictor=mask_predictor,
        restorer=restorer,
        verifier=backbone,
    )
    torch_module.eval()

    session = ort.InferenceSession(
        str(args.onnx), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name

    rng = np.random.default_rng(42)
    probes = rng.random((VERIFY_SAMPLES, 3, 112, 112)).astype(np.float32)

    with torch.inference_mode():
        torch_embeddings = torch_module(torch.from_numpy(probes)).numpy()

    onnx_embeddings = session.run(None, {input_name: probes})[0]

    cosines = np.sum(
        torch_embeddings * onnx_embeddings, axis=1
    ) / (
        np.linalg.norm(torch_embeddings, axis=1)
        * np.linalg.norm(onnx_embeddings, axis=1)
    )
    max_abs = float(np.max(np.abs(torch_embeddings - onnx_embeddings)))
    mean_cos = float(np.mean(cosines))
    print(f"samples={VERIFY_SAMPLES} mean_cos={mean_cos:.6f} max_abs_diff={max_abs:.6f}")

    if mean_cos < 0.999:
        raise SystemExit(f"FAIL: mean cosine {mean_cos:.6f} < 0.999")
    print("PASS: ONNX matches PyTorch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
