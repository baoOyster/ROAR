import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from eartrust.models.edgeface import EdgeFaceVerifier


class _TinyBackbone(nn.Module):
    def forward(self, images):
        pooled = images.mean(dim=(2, 3))
        return F.normalize(pooled, dim=1)


def test_edgeface_freezes_backbone_and_normalizes() -> None:
    verifier = EdgeFaceVerifier(_TinyBackbone(), input_size=64)
    images = torch.rand(4, 3, 64, 64)

    embeddings = verifier(images)

    assert embeddings.shape == (4, 3)
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(4), atol=1e-6)
    assert all(not parameter.requires_grad for parameter in verifier.parameters())
    assert not verifier.training

    verifier.train()
    assert not verifier.training


def test_edgeface_rejects_wrong_shape() -> None:
    verifier = EdgeFaceVerifier(_TinyBackbone(), input_size=64)

    with pytest.raises(ValueError, match="spatial size"):
        verifier(torch.rand(2, 3, 32, 32))
