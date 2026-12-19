"""Sustained-load latency benchmark for the ROAR restored path on the Pi.

Runs ON THE RASPBERRY PI (rule 5 in README): measures per-inference latency
p50/p95 over a configurable duration of continuous load, peak RSS, model
load time, and CPU throttle state before/after. Emits JSON so the result can
be copied to results/tables/ without retyping.

Usage on the Pi:
    python benchmark_pi.py --model roar_telea_int8.onnx --duration 600

The benchmark uses random fixed probes (seed 42); accuracy is measured
separately on the full test set on the host, never here.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

SEED = 42
WARMUP_ITERATIONS = 10


def _throttled() -> str | None:
    """Read the Pi throttle flag; returns None on non-Pi platforms."""
    try:
        result = subprocess.run(
            ["vcgencmd", "get_throttled"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    value = result.stdout.strip().split("=", 1)[-1]
    return value or None


def _temperature() -> float | None:
    try:
        result = subprocess.run(
            ["vcgencmd", "measure_temp"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    try:
        return float(result.stdout.split("=")[1].split("'")[0])
    except (IndexError, ValueError):
        return None


def _peak_rss_kb() -> int | None:
    """Peak RSS of the current process in kB (Linux via /proc, else None)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("no latency samples collected")
    return float(np.percentile(np.asarray(values), pct))


def _make_probes(count: int, seed: int, input_size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((count, 3, input_size, input_size)).astype(np.float32)


def run_benchmark(
    model_path: str | Path,
    *,
    duration_seconds: float,
    input_size: int = 112,
    seed: int = SEED,
    warmup: int = WARMUP_ITERATIONS,
) -> dict[str, Any]:
    model_path = Path(model_path).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    providers = ["CPUExecutionProvider"]
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    load_start = time.perf_counter()
    session = ort.InferenceSession(
        str(model_path), sess_options=session_options, providers=providers
    )
    load_seconds = time.perf_counter() - load_start

    input_name = session.get_inputs()[0].name
    expected_shape = session.get_inputs()[0].shape
    single_probe = _make_probes(1, seed, input_size)

    for _ in range(warmup):
        session.run(None, {input_name: single_probe})

    throttle_before = _throttled()
    temp_before = _temperature()
    samples: list[float] = []
    deadline = time.perf_counter() + duration_seconds
    iterations = 0
    while time.perf_counter() < deadline:
        start = time.perf_counter()
        session.run(None, {input_name: single_probe})
        samples.append((time.perf_counter() - start) * 1000.0)
        iterations += 1

    throttle_after = _throttled()
    temp_after = _temperature()

    return {
        "model": str(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "onnxruntime_version": ort.__version__,
        "providers": providers,
        "input_shape_expected": str(expected_shape),
        "load_seconds": load_seconds,
        "duration_seconds": duration_seconds,
        "iterations": iterations,
        "latency_ms": {
            "min": min(samples),
            "p50": _percentile(samples, 50),
            "p95": _percentile(samples, 95),
            "p99": _percentile(samples, 99),
            "max": max(samples),
            "mean": float(np.mean(samples)),
        },
        "throughput_fps": 1000.0 / _percentile(samples, 50),
        "peak_rss_kb": _peak_rss_kb(),
        "throttle_before": throttle_before,
        "throttle_after": throttle_after,
        "temperature_c": {"before": temp_before, "after": temp_after},
        "platform": platform.platform(),
        "seed": seed,
        "warmup_iterations": warmup,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    result = run_benchmark(args.model, duration_seconds=args.duration)
    text = json.dumps(result, indent=2)
    print(text)

    output = args.output or Path(f"benchmark_{args.model.stem}.json")
    output.write_text(text + "\n", encoding="utf-8")
    print(f"written: {output}")

    throttle = result["throttle_after"]
    if throttle not in (None, "0x0"):
        print(
            f"WARNING: throttle flag after run is {throttle}; "
            "sustained numbers may be throttled — record it in the table."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
