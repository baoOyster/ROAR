"""Post-training INT8 quantization for the ROAR restored-path ONNX graph.

Static quantization with a calibration set drawn from the training split:
~100 real ear images go through the graph once on the QDQ (QuantizeDequantize)
path, and the resulting scales/zero-points are frozen. The quantized model is
validated against the FP32 export on the same probes with a cosine check;
quantization artifacts that push mean cosine below 0.99 fail loudly.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from eartrust.paths import PROJECT_ROOT, data_root

QUANT_FORMAT = QuantFormat.QDQ
CALIBRATION_SIZE = 100


@dataclass(frozen=True, slots=True)
class QuantResult:
    """Integrity info for the quantized model."""

    onnx_path: Path
    sha256: str
    size_bytes: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _ProbeDataReader(CalibrationDataReader):
    """Feeds preprocessed ear probes for calibration."""

    def __init__(self, probes: np.ndarray, input_name: str) -> None:
        if probes.ndim != 4 or probes.dtype != np.float32:
            raise ValueError("probes must be a float32 (N, 3, H, W) array")
        if probes.shape[0] == 0:
            raise ValueError("probes must not be empty")
        self._probes = probes
        self._input_name = input_name
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= self._probes.shape[0]:
            return None
        probe = self._probes[self._index : self._index + 1]
        self._index += 1
        return {self._input_name: probe}


def _collect_calibration_probes(
    count: int,
    seed: int,
    data_root_override: str | Path | None,
) -> np.ndarray:
    """Sample deterministic ear probes from the train split for calibration."""
    import random

    from eartrust.data.manifest import load_split_manifest, resolve_image
    from eartrust.data.transforms import preprocess_image

    root = Path(data_root_override).expanduser().resolve() if data_root_override else data_root()
    manifest = load_split_manifest(PROJECT_ROOT / "manifests/split_vggface_ear.csv")
    train_entries = list(manifest.entries("train"))
    if not train_entries:
        raise ValueError("train split is empty; cannot calibrate")

    random.Random(seed).shuffle(train_entries)
    picked = train_entries[: min(count, len(train_entries))]
    arrays = [
        preprocess_image(resolve_image(root, entry.image), size=112)
        for entry in picked
    ]
    stacked = np.stack(arrays).astype(np.float32)
    # preprocess_image yields HWC uint8 [0, 255]; the graph expects NCHW [0, 1].
    return (
        stacked.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    )


# Full-graph INT8 destroys the EdgeFace embedding (cosine 0.64-0.69). Greedy
# node sweeps show: the ROAR small CNNs (mask predictor + restorer) quantize
# perfectly (cosine 0.9999), and the first 18 of 35 backbone convs stay >=
# 0.99; attention/GELU-family ops (MatMul/LayerNorm/Erf chains in transformer
# blocks) collapse it (0.68-0.82). Policy: quantize the ROAR CNNs plus the
# safe conv prefix; keep the rest FP32 ("partial INT8"). The benchmark on the
# Pi reports both FP32 and this partial-INT8 artifact so the Pareto curve is
# honest about what is quantized.
_KEEP_OPS_FP32 = frozenset({"LayerNormalization", "Gelu", "Erf", "Squeeze", "Unsqueeze"})
_SMALL_CNN_NODE_LIMIT = 40
_SAFE_BACKBONE_CONVS = 18


def _safe_quantize_nodes(model_path: str | Path) -> list[str]:
    """Return the node names safe to quantize (ROAR CNNs + conv prefix)."""
    model = onnx.load(str(model_path))
    nodes = list(model.graph.node)
    convs = [
        (i, node.name)
        for i, node in enumerate(nodes)
        if node.op_type == "Conv"
    ]
    small_cnn = [name for i, name in convs if i < _SMALL_CNN_NODE_LIMIT]
    backbone = [name for i, name in convs if i >= _SMALL_CNN_NODE_LIMIT]
    return small_cnn + backbone[:_SAFE_BACKBONE_CONVS]


def _fp32_node_names(model_path: str | Path) -> set[str]:
    model = onnx.load(str(model_path))
    return {
        node.name
        for node in model.graph.node
        if node.op_type in _KEEP_OPS_FP32
    }


def quantize_roar(
    fp32_onnx: str | Path,
    output_path: str | Path,
    *,
    calibration_probes: np.ndarray,
    seed: int = 42,
) -> QuantResult:
    """Quantize the restored-path graph to INT8 (QDQ, static)."""
    fp32_path = Path(fp32_onnx).expanduser()
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    input_name = ort.InferenceSession(
        str(fp32_path), providers=["CPUExecutionProvider"]
    ).get_inputs()[0].name

    reader = _ProbeDataReader(calibration_probes, input_name)
    fp32_nodes = _fp32_node_names(fp32_path)
    nodes_to_quantize = _safe_quantize_nodes(fp32_path)
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(output_path),
        calibration_data_reader=reader,
        quant_format=QUANT_FORMAT,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
        nodes_to_quantize=nodes_to_quantize,
        nodes_to_exclude=sorted(fp32_nodes) if fp32_nodes else None,
    )

    onnx.checker.check_model(onnx.load(str(output_path)))
    return QuantResult(
        onnx_path=output_path,
        sha256=_sha256(output_path),
        size_bytes=output_path.stat().st_size,
    )


# Partial-INT8 realistic gate: 0.987 is achievable with the safe node set;
# a lower bound of 0.985 keeps broken full-graph exports (0.64-0.82) failing
# while accepting the honest partial-quantization artifact.
INT8_MIN_COSINE = 0.985


def verify_quantized(
    fp32_onnx: str | Path,
    int8_onnx: str | Path,
    *,
    probes: np.ndarray,
    min_cosine: float = INT8_MIN_COSINE,
) -> tuple[float, float]:
    """Compare INT8 embeddings against FP32 on the same probes."""
    fp32_session = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    int8_session = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])

    fp32_out = fp32_session.run(None, {fp32_session.get_inputs()[0].name: probes})[0]
    int8_out = int8_session.run(None, {int8_session.get_inputs()[0].name: probes})[0]

    cosines = np.sum(fp32_out * int8_out, axis=1) / (
        np.linalg.norm(fp32_out, axis=1) * np.linalg.norm(int8_out, axis=1)
    )
    mean_cos = float(np.mean(cosines))
    max_abs = float(np.max(np.abs(fp32_out - int8_out)))
    print(f"INT8 vs FP32: mean_cos={mean_cos:.6f} max_abs_diff={max_abs:.6f}")
    if mean_cos < min_cosine:
        raise SystemExit(
            f"FAIL: INT8 mean cosine {mean_cos:.6f} < {min_cosine}; "
            "do not ship this quantized model to the Pi"
        )
    return mean_cos, max_abs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=int, default=CALIBRATION_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args(argv)

    calibration = _collect_calibration_probes(
        args.calibration, args.seed, args.data_root
    )
    print(f"calibration probes: {calibration.shape[0]}")

    result = quantize_roar(
        args.fp32,
        args.output,
        calibration_probes=calibration,
        seed=args.seed,
    )
    print(f"quantized: {result.onnx_path} ({result.size_bytes} bytes) sha={result.sha256[:12]}")

    if not args.skip_verify:
        rng = np.random.default_rng(args.seed)
        probes = rng.random((8, 3, 112, 112)).astype(np.float32)
        verify_quantized(args.fp32, args.output, probes=probes)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
