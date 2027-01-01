"""Regression: ROAR checkpoints must not overwrite the config-pinned verifier.

Colab checkpoints embed the frozen verifier weights (``verifier.backbone.*``).
Loading them silently rolls the verifier back to the version used when the
ROAR checkpoint was trained (see protocol v1.11/v1.13 rerun incident).
"""

from __future__ import annotations

import torch
from torch import nn

from eartrust.models.roar import ROARConfig, ROARPipeline, strip_verifier_state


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
    stripped = strip_verifier_state(state)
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
        strip_verifier_state({**trainable, **stale}), strict=False
    )
    assert not unexpected, f"unexpected keys: {unexpected}"
    assert all(key.startswith("verifier.") for key in missing)
    # The trainable parts were loaded; the stale verifier block was not.
    loaded_stale = any(
        name.startswith("verifier.") and bool(torch.all(param == 1.0).item())
        for name, param in pipeline.named_parameters()
    )
    assert not loaded_stale, "stale verifier weights were loaded into the pipeline"


def test_resume_load_keeps_config_verifier() -> None:
    from eartrust.train.train_roar import _load_resume_pipeline

    pipeline = ROARPipeline.from_config(ROARConfig(), _DummyVerifier())
    with torch.no_grad():
        for param in pipeline.verifier.parameters():
            param.fill_(2.0)
        for param in pipeline.restorer.parameters():
            param.fill_(0.0)
    stale = {
        key: torch.full_like(value, 9.0 if key.startswith("verifier.") else 5.0)
        for key, value in pipeline.state_dict().items()
    }
    _load_resume_pipeline(pipeline, {"pipeline": stale})
    assert all(
        bool((param == 2.0).all()) for param in pipeline.verifier.parameters()
    ), "resume overwrote the config-pinned verifier"
    assert all(
        bool((param == 5.0).all()) for param in pipeline.restorer.parameters()
    )


def test_stage2_head_loss_reaches_head_parameters() -> None:
    from eartrust.train.train_roar import _stage2_head_loss

    torch.manual_seed(0)
    pipeline = ROARPipeline.from_config(ROARConfig(), _DummyVerifier())
    head = pipeline.reliability_head
    enroll = torch.nn.functional.normalize(torch.randn(16, 512), dim=1)
    probe_original = torch.nn.functional.normalize(
        enroll * 0.3 + 0.1 * torch.randn_like(enroll), dim=1
    )
    probe_restored = torch.nn.functional.normalize(
        enroll * 0.9 + 0.05 * torch.randn_like(enroll), dim=1
    )
    loss = _stage2_head_loss(pipeline, enroll, probe_original, probe_restored)
    loss.backward()
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads), (
        "stage-2 loss produced no gradient for the reliability head"
    )
