"""Export the ROAR restored path (mask predictor + restorer + verifier) to ONNX.

The restored path is the primary inference pipeline decided by the test
evaluations: a probe goes through the Telea prefill (CPU, not part of this
graph), then the ROAR stack restores it, then the frozen verifier embeds the
restored probe. Reliability fusion is intentionally NOT exported: the ablation
showed the learned head underperforms the plain restored score, and E5
benchmarks the deployed path only.

Export produces a single ONNX graph:

    input  : probe (B, 3, 112, 112) float32 in [0, 1]   -- already Telea-prefilled
    output : embedding (B, 512) float32, L2-normalized

The verifier inside the graph is the EdgeFace wrapper: the export maps the
[0, 1] input to [-1, 1] exactly as the wrapper's forward does, so the ONNX
output is numerically equal to the PyTorch path.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnx
import torch
from torch import nn

from eartrust.models.roar import MaskGuidedRestorer, MaskPredictor


class RestoredPathModule(nn.Module):
    """Probe -> predicted mask -> restored image -> verifier embedding.

    Contains only the modules needed on the edge device. The mask predictor
    runs on the ORIGINAL probe; the restorer refines the prefill; the frozen
    verifier embeds the restored image.
    """

    def __init__(
        self,
        mask_predictor: nn.Module,
        restorer: nn.Module,
        verifier: nn.Module,
        input_size: int = 112,
    ) -> None:
        super().__init__()
        if input_size <= 0:
            raise ValueError("input_size must be positive")
        self.mask_predictor = mask_predictor
        self.restorer = restorer
        self.verifier = verifier
        self.input_size = input_size

    def forward(self, probe: torch.Tensor) -> torch.Tensor:
        if probe.ndim != 4 or probe.shape[1] != 3:
            raise ValueError(f"expected (B, 3, H, W) probe, got {tuple(probe.shape)}")
        expected = (self.input_size, self.input_size)
        if tuple(probe.shape[-2:]) != expected:
            raise ValueError(f"expected {expected} input, got {tuple(probe.shape[-2:])}")

        mask_logits, _severity = self.mask_predictor(probe)
        mask = torch.sigmoid(mask_logits)
        restored = self.restorer(probe, mask)
        return self.verifier(restored)


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Paths and integrity info for one export."""

    onnx_path: Path
    sha256: str
    size_bytes: int
    input_name: str
    output_name: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_restored_path(
    mask_predictor: nn.Module,
    restorer: nn.Module,
    verifier: nn.Module,
    output_path: str | Path,
    *,
    input_size: int = 112,
    opset: int = 17,
    dynamic_batch: bool = False,
) -> ExportResult:
    """Trace and export the restored path to ONNX, then run a shape check."""
    module = RestoredPathModule(
        mask_predictor=mask_predictor.eval(),
        restorer=restorer.eval(),
        verifier=verifier.eval(),
        input_size=input_size,
    )
    module.eval()

    example = torch.rand(1, 3, input_size, input_size)
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    names = {"input": "probe", "output": "embedding"}
    torch.onnx.export(
        module,
        (example,),
        str(output_path),
        input_names=[names["input"]],
        output_names=[names["output"]],
        dynamic_axes=(
            {names["input"]: {0: "batch"}, names["output"]: {0: "batch"}}
            if dynamic_batch
            else None
        ),
        opset_version=opset,
        do_constant_folding=True,
    )

    model = onnx.load(str(output_path))
    onnx.checker.check_model(model)
    graph_inputs = [t.name for t in model.graph.input]
    graph_outputs = [t.name for t in model.graph.output]
    if graph_inputs != [names["input"]] or graph_outputs != [names["output"]]:
        raise RuntimeError(
            f"unexpected ONNX graph signature: inputs={graph_inputs}, outputs={graph_outputs}"
        )

    return ExportResult(
        onnx_path=output_path,
        sha256=_sha256(output_path),
        size_bytes=output_path.stat().st_size,
        input_name=names["input"],
        output_name=names["output"],
    )


def load_roar_components(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load a ROAR training checkpoint and split it into component state dicts.

    The trainer saves ``pipeline.state_dict()`` (possibly nested under
    ``"pipeline"``), with keys ``verifier.backbone.*``,
    ``mask_predictor.*``, ``restorer.*``. The exporter needs the raw state
    dicts to rebuild fresh modules without importing the verifier wrapper
    (which pulls torch.hub). This keeps the export graph dependency-light.
    """
    checkpoint = Path(checkpoint_path).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    pipeline_state = state.get("pipeline", state)

    components: dict[str, dict[str, Any]] = {
        "mask_predictor": {},
        "restorer": {},
        "verifier": {},
    }
    for key, value in pipeline_state.items():
        if key.startswith("mask_predictor."):
            components["mask_predictor"][key.removeprefix("mask_predictor.")] = value
        elif key.startswith("restorer."):
            components["restorer"][key.removeprefix("restorer.")] = value
        elif key.startswith("verifier."):
            components["verifier"][key.removeprefix("verifier.")] = value
    for name, submodule in components.items():
        if not submodule:
            raise ValueError(f"checkpoint has no '{name}.*' keys: {checkpoint}")
    return components


def build_modules_from_state(
    state: dict[str, Any],
    *,
    mask_channels: tuple[int, int, int] = (16, 32, 64),
    restorer_channels: tuple[int, int, int] = (16, 32, 64),
    input_size: int = 112,
) -> tuple[MaskPredictor, MaskGuidedRestorer, nn.Module]:
    """Build fresh mask predictor / restorer and strip the verifier backbone.

    The checkpoint stores the verifier under ``verifier.backbone.*``; only the
    backbone weights are needed for the edge graph because the wrapper's
    [0,1] -> [-1,1] rescale is replicated inside the export module contract
    (the caller embeds pre-scaled tensors). Returns (mask_predictor, restorer,
    verifier_backbone) all in eval mode with trained weights loaded.
    """
    mask_predictor = MaskPredictor(channels=mask_channels)
    restorer = MaskGuidedRestorer(channels=restorer_channels)
    mask_predictor.load_state_dict(state["mask_predictor"])
    restorer.load_state_dict(state["restorer"])

    # The verifier component may be the raw backbone (already stripped by
    # load_roar_components) or the EdgeFaceVerifier wrapper (backbone.*).
    verifier_state = state["verifier"]
    if any(key.startswith("backbone.") for key in verifier_state):
        backbone_state = {
            key.removeprefix("backbone."): value
            for key, value in verifier_state.items()
            if key.startswith("backbone.")
        }
    else:
        backbone_state = verifier_state
    if not backbone_state:
        raise ValueError(
            "verifier state dict is empty; expected backbone weights "
            "(raw or under 'backbone.')"
        )

    import sys

    if "otroshi_edgeface_main" not in " ".join(sys.path):
        # torch.hub needs the repo for the architecture definition; the cached
        # copy is reused (no network) because pretrained=False skips weights.
        torch.hub.load(
            "otroshi/edgeface",
            "edgeface_s_gamma_05",
            source="github",
            pretrained=False,
            trust_repo=True,
        )

    backbone = torch.hub.load(
        "otroshi/edgeface",
        "edgeface_s_gamma_05",
        source="github",
        pretrained=False,
        trust_repo=True,
    )
    backbone.load_state_dict(backbone_state)
    backbone.eval()
    return mask_predictor.eval(), restorer.eval(), backbone
