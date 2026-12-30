"""EdgeFace loading, frozen verification, and ear fine-tuning support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor, nn
from torch.nn import functional as F

DEFAULT_EDGEFACE_VARIANT = "edgeface_s_gamma_05"
EDGEFACE_INPUT_SIZE = 112
EDGEFACE_HF_REPOS = {
    "edgeface_base": "Idiap/EdgeFace-Base",
    "edgeface_xxs": "Idiap/EdgeFace-XXS",
    "edgeface_s_gamma_05": "Idiap/EdgeFace-S-GAMMA",
    # Gated repo: requires HF_TOKEN with the license accepted on the HF page.
    "edgeface_m_gamma_06": "Idiap/EdgeFace-M-GAMMA",
}


def load_edgeface_backbone(
    variant: str = DEFAULT_EDGEFACE_VARIANT,
    checkpoint: str | Path | None = None,
    repo_id: str | None = None,
    filename: str | None = None,
    revision: str | None = None,
    **hub_kwargs: Any,
) -> nn.Module:
    """Load the EdgeFace architecture and its weights without freezing it.

    The upstream hub helper downloads checkpoints from GitLab, which is
    unreliable on some networks. We load the architecture with
    ``pretrained=False`` and load weights from Hugging Face instead.
    """
    if checkpoint is None:
        repo_id = repo_id or EDGEFACE_HF_REPOS.get(variant)
        if repo_id is None:
            raise ValueError(
                f"no default Hugging Face checkpoint for {variant!r}; "
                "pass checkpoint=... or repo_id=..."
            )
        checkpoint = hf_hub_download(
            repo_id=repo_id,
            filename=filename or f"{variant}.pt",
            revision=revision,
        )
    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    backbone = torch.hub.load(
        "otroshi/edgeface",
        variant,
        source="github",
        pretrained=False,
        trust_repo=True,
        **hub_kwargs,
    )
    state_dict = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    backbone.load_state_dict(state_dict)
    return backbone


class EdgeFaceVerifier(nn.Module):
    """EdgeFace backbone with a fixed, L2-normalized embedding output.

    The backbone is frozen: it is loaded once, kept in eval mode, and never
    receives gradients. Inputs are float tensors in [0, 1] with shape
    (B, 3, 112, 112); EdgeFace expects [-1, 1], so the wrapper rescales them.
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_size: int = EDGEFACE_INPUT_SIZE,
    ) -> None:
        super().__init__()
        if input_size <= 0:
            raise ValueError("input_size must be positive")
        self.backbone = backbone
        self.input_size = input_size
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @classmethod
    def from_pretrained(
        cls,
        variant: str = DEFAULT_EDGEFACE_VARIANT,
        checkpoint: str | Path | None = None,
        repo_id: str | None = None,
        filename: str | None = None,
        revision: str | None = None,
        **hub_kwargs: Any,
    ) -> EdgeFaceVerifier:
        """Load a frozen verifier from a local or Hugging Face checkpoint."""
        backbone = load_edgeface_backbone(
            variant=variant,
            checkpoint=checkpoint,
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            **hub_kwargs,
        )
        return cls(backbone)

    def train(self, mode: bool = True) -> EdgeFaceVerifier:
        """Keep the frozen verifier in eval mode regardless of the parent mode."""
        super().train(False)
        return self

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                f"expected images with shape (B, 3, H, W), got {tuple(images.shape)}"
            )
        expected = (self.input_size, self.input_size)
        if tuple(images.shape[-2:]) != expected:
            raise ValueError(
                f"expected spatial size {expected}, got {tuple(images.shape[-2:])}"
            )

        embeddings = self.backbone(images.clamp(0.0, 1.0) * 2.0 - 1.0)
        if isinstance(embeddings, (tuple, list)):
            embeddings = embeddings[0]
        if embeddings.ndim != 2:
            raise ValueError(
                f"backbone must return (B, D) embeddings, got {tuple(embeddings.shape)}"
            )
        return F.normalize(embeddings, dim=1)
