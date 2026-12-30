"""ArcFace head and trainable ear verifier used before E0 freezing."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ArcMarginProduct(nn.Module):
    """Additive angular margin classifier for identity fine-tuning."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        margin: float = 0.30,
        scale: float = 30.0,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0 or num_classes < 2:
            raise ValueError("embedding_dim must be positive and num_classes >= 2")
        if not 0.0 < margin < math.pi:
            raise ValueError("margin must be in (0, pi)")
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.margin = margin
        self.scale = scale
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: Tensor, labels: Tensor) -> Tensor:
        if embeddings.ndim != 2:
            raise ValueError("embeddings must have shape (B, D)")
        if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
            raise ValueError("labels must have shape (B,)")
        if labels.min() < 0 or labels.max() >= self.weight.shape[0]:
            raise ValueError("labels are outside the classifier range")

        cosine = F.linear(
            F.normalize(embeddings, dim=1),
            F.normalize(self.weight, dim=1),
        ).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt(1.0 - cosine.pow(2))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.threshold, phi, cosine - self.mm)
        one_hot = F.one_hot(labels, num_classes=self.weight.shape[0]).to(cosine.dtype)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.scale


class FinetuneModel(nn.Module):
    """EdgeFace backbone plus an ArcFace identity head."""

    def __init__(
        self,
        backbone: nn.Module,
        embedding_dim: int,
        num_classes: int,
        *,
        input_size: int = 112,
        margin: float = 0.30,
        scale: float = 30.0,
        embedding_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_size <= 0:
            raise ValueError("input_size must be positive")
        if not 0.0 <= embedding_dropout < 1.0:
            raise ValueError("embedding_dropout must be in [0, 1)")
        self.backbone = backbone
        self.input_size = input_size
        self.dropout = nn.Dropout(p=embedding_dropout)
        self.arcface = ArcMarginProduct(
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            margin=margin,
            scale=scale,
        )

    def embed(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape (B, 3, H, W)")
        if tuple(images.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError(f"expected {self.input_size}x{self.input_size} images")
        embeddings = self.backbone(images.clamp(0.0, 1.0) * 2.0 - 1.0)
        if isinstance(embeddings, (tuple, list)):
            embeddings = embeddings[0]
        if embeddings.ndim != 2:
            raise ValueError("backbone must return (B, D) embeddings")
        embeddings = self.dropout(embeddings)
        return F.normalize(embeddings, dim=1)

    def forward(self, images: Tensor, labels: Tensor) -> Tensor:
        return self.arcface(self.embed(images), labels)
