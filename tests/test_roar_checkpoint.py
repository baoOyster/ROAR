"""Regression: ROAR checkpoints must not overwrite the config-pinned verifier.

Colab checkpoints embed the frozen verifier weights (``verifier.backbone.*``).
Loading them silently rolls the verifier back to the version used when the
ROAR checkpoint was trained (see protocol v1.11/v1.13 rerun incident).
"""

from __future__ import annotations

import torch
from torch import nn

from eartrust.eval.run_roar import _strip_module_prefix
from eartrust.models.roar import ROARConfig, ROARPipeline


class _DummyVerifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(4, 4)


def test_strip_drops_verifier_keys() -> None:
    state = {
        "verifier.backbone.model.stem.0.weight": torch.zeros(2, 2),
        "verifier.backbone.model.stem.0.bias": torch.zeros(2),
        "mask_predictor.encoder.0.0.weight": torch.zeros(2, 2),
        "restorer.encoder.0.0.weight": torch.zeros(2, 2),
        "reliability_head.fc.weight": torch.zeros(2, 2),
    }
    stripped = _strip_module_prefix(state)
    assert set(stripped) == {
        "mask_predictor.encoder.0.0.weight",
        "restorer.encoder.0.0.weight",
        "reliability_head.fc.weight",
    }


def test_pipeline_load_ignores_baked_verifier() -> None:
    pipeline = ROARPipeline.from_config(ROARConfig(), _DummyVerifier())
    trainable = {
        name: torch.zeros_like(param)
        for name, param in pipeline.named_parameters()
        if not name.startswith("verifier.")
    }
    stale = {
        name: torch.ones_like(param)
        for name, param in pipeline.named_parameters()
        if name.startswith("verifier.")
    }
    missing, unexpected = pipeline.load_state_dict(
        _strip_module_prefix({**trainable, **stale}), strict=False
    )
    assert not unexpected, f"unexpected keys: {unexpected}"
    assert all(key.startswith("verifier.") for key in missing)
    # The trainable parts were loaded; the stale verifier block was not.
    loaded_stale = any(
        name.startswith("verifier.") and bool(torch.all(param == 1.0).item())
        for name, param in pipeline.named_parameters()
    )
    assert not loaded_stale, "stale verifier weights were loaded into the pipeline"
