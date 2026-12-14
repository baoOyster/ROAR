import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from eartrust.models.arcface import ArcMarginProduct, FinetuneModel


class _DummyBackbone(nn.Module):
    def forward(self, images):
        pooled = images.mean(dim=(2, 3))
        return torch.cat((pooled, torch.ones_like(pooled[:, :1])), dim=1)


def test_arcface_logits_and_backward() -> None:
    head = ArcMarginProduct(embedding_dim=4, num_classes=3, margin=0.3, scale=30.0)
    embeddings = F.normalize(torch.randn(2, 4), dim=1)
    labels = torch.tensor([0, 2])

    logits = head(embeddings, labels)
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()

    assert logits.shape == (2, 3)
    assert head.weight.grad is not None
    assert torch.isfinite(loss)


def test_finetune_model_embedding_and_forward() -> None:
    model = FinetuneModel(
        _DummyBackbone(),
        embedding_dim=4,
        num_classes=3,
        input_size=16,
    )
    images = torch.rand(2, 3, 16, 16)
    labels = torch.tensor([1, 2])

    embeddings = model.embed(images)
    logits = model(images, labels)

    assert embeddings.shape == (2, 4)
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(2), atol=1e-6)
    assert logits.shape == (2, 3)
