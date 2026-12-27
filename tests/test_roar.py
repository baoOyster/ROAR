import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from eartrust.losses import (
    RestorationLoss,
    RestorationLossWeights,
    adversarial_bce,
    generator_adversarial_bce,
)
from eartrust.models.roar import (
    MaskGuidedRestorer,
    MaskPredictor,
    PatchDiscriminator,
    ReliabilityHead,
    RestorationOutput,
    ROARConfig,
    ROARPipeline,
)


class _DummyVerifier(nn.Module):
    def __init__(self, embedding_dim: int = 8) -> None:
        super().__init__()
        self.projection = nn.Linear(3, embedding_dim)

    def forward(self, images):
        pooled = images.mean(dim=(2, 3))
        return F.normalize(self.projection(pooled), dim=1)


def _pipeline(embedding_dim: int = 8, channels=(8, 16, 32)):
    return ROARPipeline(
        verifier=_DummyVerifier(embedding_dim),
        embedding_dim=embedding_dim,
        input_size=64,
        mask_predictor=MaskPredictor(channels=channels),
        restorer=MaskGuidedRestorer(channels=channels),
        reliability_head=ReliabilityHead(embedding_dim, hidden_dim=16),
    )


def test_mask_predictor_shapes_and_ranges() -> None:
    predictor = MaskPredictor(channels=(8, 16, 32))
    logits, severity = predictor(torch.rand(2, 3, 64, 64))

    assert logits.shape == (2, 1, 64, 64)
    assert severity.shape == (2, 1)
    assert torch.all((severity >= 0) & (severity <= 1))


def test_mask_guided_restorer_shapes_and_range() -> None:
    restorer = MaskGuidedRestorer(channels=(8, 16, 32))
    images = torch.rand(2, 3, 64, 64)
    mask = torch.rand(2, 1, 64, 64)

    restored = restorer(images, mask)

    assert restored.shape == images.shape
    assert torch.all((restored >= 0) & (restored <= 1))


def test_reliability_head_weights_sum_to_one() -> None:
    head = ReliabilityHead(embedding_dim=8, hidden_dim=16)
    original_a = F.normalize(torch.randn(2, 8), dim=1)
    original_b = F.normalize(torch.randn(2, 8), dim=1)
    restored_a = F.normalize(torch.randn(2, 8), dim=1)
    restored_b = F.normalize(torch.randn(2, 8), dim=1)
    original_score = torch.rand(2) * 2 - 1
    restored_score = torch.rand(2) * 2 - 1

    weights, gate_logits = head(
        original_a,
        original_b,
        restored_a,
        restored_b,
        original_score,
        restored_score,
    )

    assert weights.shape == (2, 2)
    assert gate_logits.shape == (2, 1)
    assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-6)


def test_patch_discriminator_shape() -> None:
    discriminator = PatchDiscriminator(channels=(8, 16, 32))
    logits = discriminator(torch.rand(2, 3, 64, 64))

    assert logits.shape[:2] == (2, 1)
    assert logits.ndim == 4


def test_roar_pipeline_pair_forward() -> None:
    pipeline = _pipeline()
    images_a = torch.rand(2, 3, 64, 64)
    images_b = torch.rand(2, 3, 64, 64)
    masks_a = torch.zeros(2, 1, 64, 64)
    masks_b = (torch.rand(2, 1, 64, 64) > 0.5).float()

    output = pipeline.pair_forward(images_a, images_b, masks_a, masks_b)

    assert output.original_score.shape == (2,)
    assert output.restored_score.shape == (2,)
    assert output.fused_score.shape == (2,)
    assert output.weights.shape == (2, 2)
    assert output.gate_logits.shape == (2, 1)
    expected = (
        output.weights[:, 0] * output.original_score
        + output.weights[:, 1] * output.restored_score
    )
    assert torch.allclose(output.fused_score, expected)
    assert all(not p.requires_grad for p in pipeline.verifier.parameters())


def test_pipeline_predicts_mask_when_not_supplied() -> None:
    pipeline = _pipeline()

    output = pipeline.restore(torch.rand(2, 3, 64, 64))

    assert isinstance(output, RestorationOutput)
    assert output.mask.shape == (2, 1, 64, 64)
    assert output.mask_logits is not None
    assert output.severity is not None


def test_restoration_loss_backpropagates() -> None:
    verifier = _DummyVerifier()
    criterion = RestorationLoss(RestorationLossWeights(adversarial=0.0))
    restored = torch.rand(2, 3, 64, 64, requires_grad=True)
    clean = torch.rand(2, 3, 64, 64)
    mask = (torch.rand(2, 1, 64, 64) > 0.5).float()
    mask_logits = torch.randn(2, 1, 64, 64)
    predicted_severity = torch.rand(2, 1)

    total, _components = criterion(
        restored,
        clean,
        mask,
        verifier,
        mask_logits=mask_logits,
        target_mask=mask,
        predicted_severity=predicted_severity,
    )
    total.backward()

    assert total.ndim == 0
    assert restored.grad is not None


def test_masked_l1_term_only_when_weight_positive() -> None:
    verifier = _DummyVerifier()
    restored = torch.rand(2, 3, 64, 64, requires_grad=True)
    clean = torch.rand(2, 3, 64, 64)
    mask = (torch.rand(2, 1, 64, 64) > 0.5).float()

    plain = RestorationLoss(RestorationLossWeights())
    _, components = plain(restored.detach(), clean, mask, verifier)
    assert "masked" not in components

    weighted = RestorationLoss(RestorationLossWeights(masked=0.1))
    total, components = weighted(restored, clean, mask, verifier)
    assert "masked" in components
    assert float(components["masked"].detach()) >= 0.0
    total.backward()
    assert restored.grad is not None


def test_adversarial_losses_are_finite() -> None:
    real_logits = torch.randn(2, 1, 8, 8)
    fake_logits = torch.randn(2, 1, 8, 8)

    discriminator_loss = adversarial_bce(real_logits, fake_logits)
    generator_loss = generator_adversarial_bce(fake_logits)

    assert torch.isfinite(discriminator_loss)
    assert torch.isfinite(generator_loss)


def test_roar_config_round_trip(tmp_path) -> None:
    path = tmp_path / "roar.yaml"
    path.write_text(
        "input_size: 64\n"
        "embedding_dim: 8\n"
        "mask_channels: [8, 16, 32]\n"
        "restorer_channels: [8, 16, 32]\n"
        "reliability_hidden: 16\n",
        encoding="utf-8",
    )

    config = ROARConfig.from_yaml(path)

    assert config.input_size == 64
    assert config.embedding_dim == 8
    assert config.mask_channels == (8, 16, 32)
    assert config.reliability_hidden == 16
