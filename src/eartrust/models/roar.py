"""ROAR: Reliability-aware Occlusion-Aware Restoration.

The method has four differentiable parts:

1. ``MaskPredictor`` predicts an occlusion mask and severity from a probe.
2. ``MaskGuidedRestorer`` reconstructs the ear conditioned on that mask.
3. The frozen verifier embeds the original and restored probes.
4. ``ReliabilityHead`` predicts per-pair fusion weights and a gate logit.

Tensor convention: float32 images in [0, 1], shape (B, 3, H, W); masks are
(B, 1, H, W) in [0, 1].  The verifier and the training loop are responsible for
the final device/dtype placement.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F


class ConvNormAct(nn.Sequential):
    """3x3 convolution followed by GroupNorm and SiLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(4, out_channels),
            nn.SiLU(inplace=True),
        )


class MaskPredictor(nn.Module):
    """Predict a soft occlusion mask and its area ratio from an ear image."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, int, int] = (16, 32, 64),
    ) -> None:
        super().__init__()
        c0, c1, c2 = channels
        self.encoder = nn.Sequential(
            ConvNormAct(in_channels, c0),
            ConvNormAct(c0, c1, stride=2),
            ConvNormAct(c1, c2, stride=2),
            ConvNormAct(c2, c2, stride=2),
            ConvNormAct(c2, c2),
        )
        self.mask_head = nn.Conv2d(c2, 1, 1)
        self.severity_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c2, 1),
        )

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        features = self.encoder(images)
        mask_logits = self.mask_head(features)
        mask_logits = F.interpolate(
            mask_logits,
            size=images.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        severity = torch.sigmoid(self.severity_head(features))
        return mask_logits, severity


class MaskGuidedRestorer(nn.Module):
    """Small U-Net that reconstructs the ear with the mask as an extra channel."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        channels: tuple[int, int, int] = (16, 32, 64),
    ) -> None:
        super().__init__()
        c0, c1, c2 = channels
        self.enc0 = ConvNormAct(in_channels, c0)
        self.enc1 = ConvNormAct(c0, c1, stride=2)
        self.enc2 = ConvNormAct(c1, c2, stride=2)
        self.bottleneck = ConvNormAct(c2, c2 * 2, stride=2)
        self.dec2 = ConvNormAct(c2 * 2 + c2, c2)
        self.dec1 = ConvNormAct(c2 + c1, c1)
        self.dec0 = ConvNormAct(c1 + c0, c0)
        self.out = nn.Conv2d(c0, out_channels, 1)

    @staticmethod
    def _upsample_to(x: Tensor, skip: Tensor) -> Tensor:
        return F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, images: Tensor, mask: Tensor) -> Tensor:
        if mask.ndim != 4 or mask.shape[1] != 1:
            raise ValueError(
                f"expected mask with shape (B, 1, H, W), got {tuple(mask.shape)}"
            )
        if mask.shape[-2:] != images.shape[-2:]:
            raise ValueError("mask and image spatial sizes differ")

        x = torch.cat((images, mask), dim=1)
        skip0 = self.enc0(x)
        skip1 = self.enc1(skip0)
        skip2 = self.enc2(skip1)
        bottleneck = self.bottleneck(skip2)
        x = self.dec2(torch.cat((self._upsample_to(bottleneck, skip2), skip2), dim=1))
        x = self.dec1(torch.cat((self._upsample_to(x, skip1), skip1), dim=1))
        x = self.dec0(torch.cat((self._upsample_to(x, skip0), skip0), dim=1))
        return torch.sigmoid(self.out(x))


def mask_coverage(mask: Tensor, threshold: float = 0.5) -> Tensor:
    """Per-sample fraction of pixels whose mask value exceeds ``threshold``.

    Used as the occlusion detector that gates ROAR: clean probes yield near-zero
    coverage, occluded probes yield coverage near the occlusion severity.
    """
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError(
            f"expected mask with shape (B, 1, H, W), got {tuple(mask.shape)}"
        )
    return (mask > threshold).float().mean(dim=(1, 2, 3))


class ReliabilityHead(nn.Module):
    """Predict original/restored fusion weights and a verification gate."""

    def __init__(self, embedding_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if hidden_dim < 4:
            raise ValueError("hidden_dim must be at least 4")
        self.net = nn.Sequential(
            nn.Linear(4 * embedding_dim + 4, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim // 2, 3),
        )

    def forward(
        self,
        original_a: Tensor,
        original_b: Tensor,
        restored_a: Tensor,
        restored_b: Tensor,
        original_score: Tensor,
        restored_score: Tensor,
        severity_a: Tensor | None = None,
        severity_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if severity_a is None:
            severity_a = torch.zeros_like(original_score)
        if severity_b is None:
            severity_b = torch.zeros_like(original_score)
        severity_a = severity_a.reshape(severity_a.shape[0], -1).mean(
            dim=1, keepdim=True
        )
        severity_b = severity_b.reshape(severity_b.shape[0], -1).mean(
            dim=1, keepdim=True
        )
        features = torch.cat(
            (
                original_a,
                original_b,
                restored_a,
                restored_b,
                original_score[:, None],
                restored_score[:, None],
                severity_a,
                severity_b,
            ),
            dim=1,
        )
        logits = self.net(features)
        weights = torch.softmax(logits[:, :2], dim=1)
        gate_logits = logits[:, 2:3]
        return weights, gate_logits


class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator used only by the optional adversarial loss."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, int, int] = (32, 64, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = in_channels
        for channels_out in channels:
            layers.extend(
                (
                    nn.Conv2d(previous, channels_out, 4, stride=2, padding=1),
                    nn.GroupNorm(4, channels_out),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
            previous = channels_out
        layers.append(nn.Conv2d(previous, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, images: Tensor) -> Tensor:
        return self.net(images)


@dataclass(frozen=True)
class RestorationOutput:
    """Result of one ROAR restoration pass."""

    restored: Tensor
    mask: Tensor
    mask_logits: Tensor | None
    severity: Tensor | None


@dataclass(frozen=True)
class PairOutput:
    """Original, restored, and reliability-fused verification scores."""

    original_score: Tensor
    restored_score: Tensor
    fused_score: Tensor
    weights: Tensor
    gate_logits: Tensor


@dataclass(frozen=True, slots=True)
class ROARConfig:
    """Architecture values shared by the trainer and the paper config."""

    input_size: int = 112
    embedding_dim: int = 512
    mask_channels: tuple[int, int, int] = (16, 32, 64)
    restorer_channels: tuple[int, int, int] = (16, 32, 64)
    reliability_hidden: int = 128

    @classmethod
    def from_yaml(cls, path: str | Path) -> ROARConfig:
        with Path(path).open(encoding="utf-8") as handle:
            data: dict[str, Any] = yaml.safe_load(handle) or {}

        def channels(key: str, default: Iterable[int]) -> tuple[int, int, int]:
            value = tuple(int(item) for item in data.get(key, tuple(default)))
            if len(value) != 3:
                raise ValueError(f"{key} must contain exactly three integers")
            return value

        return cls(
            input_size=int(data.get("input_size", 112)),
            embedding_dim=int(data.get("embedding_dim", 512)),
            mask_channels=channels("mask_channels", (16, 32, 64)),
            restorer_channels=channels("restorer_channels", (16, 32, 64)),
            reliability_hidden=int(data.get("reliability_hidden", 128)),
        )


class ROARPipeline(nn.Module):
    """Frozen verifier plus trainable mask predictor, restorer, and gate."""

    def __init__(
        self,
        verifier: nn.Module,
        embedding_dim: int = 512,
        input_size: int = 112,
        mask_predictor: nn.Module | None = None,
        restorer: nn.Module | None = None,
        reliability_head: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if input_size <= 0:
            raise ValueError("input_size must be positive")

        self.verifier = verifier
        self.input_size = input_size
        self.mask_predictor = mask_predictor or MaskPredictor()
        self.restorer = restorer or MaskGuidedRestorer()
        self.reliability_head = reliability_head or ReliabilityHead(
            embedding_dim=embedding_dim
        )

        for parameter in self.verifier.parameters():
            parameter.requires_grad_(False)
        self.verifier.eval()

    @classmethod
    def from_config(
        cls,
        config: ROARConfig,
        verifier: nn.Module,
    ) -> ROARPipeline:
        return cls(
            verifier=verifier,
            embedding_dim=config.embedding_dim,
            input_size=config.input_size,
            mask_predictor=MaskPredictor(channels=config.mask_channels),
            restorer=MaskGuidedRestorer(channels=config.restorer_channels),
            reliability_head=ReliabilityHead(
                embedding_dim=config.embedding_dim,
                hidden_dim=config.reliability_hidden,
            ),
        )

    def _check_images(self, images: Tensor) -> None:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                f"expected images with shape (B, 3, H, W), got {tuple(images.shape)}"
            )
        if tuple(images.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError(
                f"expected {self.input_size}x{self.input_size}, "
                f"got {tuple(images.shape[-2:])}"
            )

    def restore(self, images: Tensor, mask: Tensor | None = None) -> RestorationOutput:
        """Restore one batch, predicting the mask unless a target mask is given."""
        self._check_images(images)
        if mask is None:
            mask_logits, severity = self.mask_predictor(images)
            predicted_mask = torch.sigmoid(mask_logits)
        else:
            if mask.ndim != 4 or mask.shape[1] != 1:
                raise ValueError(
                    f"expected mask with shape (B, 1, H, W), got {tuple(mask.shape)}"
                )
            if mask.shape[-2:] != images.shape[-2:]:
                raise ValueError("mask and image spatial sizes differ")
            mask_logits = None
            severity = None
            predicted_mask = mask

        restored = self.restorer(images, predicted_mask)
        return RestorationOutput(
            restored=restored,
            mask=predicted_mask,
            mask_logits=mask_logits,
            severity=severity,
        )

    def embed(self, images: Tensor) -> Tensor:
        return self.verifier(images)

    def pair_forward(
        self,
        images_a: Tensor,
        images_b: Tensor,
        masks_a: Tensor | None = None,
        masks_b: Tensor | None = None,
    ) -> PairOutput:
        """Compute original, restored, and reliability-fused pair scores."""
        self._check_images(images_a)
        self._check_images(images_b)

        original_a = self.verifier(images_a)
        original_b = self.verifier(images_b)
        restore_a = self.restore(images_a, masks_a)
        restore_b = self.restore(images_b, masks_b)
        restored_emb_a = self.verifier(restore_a.restored)
        restored_emb_b = self.verifier(restore_b.restored)

        severity_a = restore_a.severity
        if severity_a is None:
            severity_a = restore_a.mask.mean(dim=(1, 2, 3), keepdim=True)
        severity_b = restore_b.severity
        if severity_b is None:
            severity_b = restore_b.mask.mean(dim=(1, 2, 3), keepdim=True)

        original_score = (original_a * original_b).sum(dim=1)
        restored_score = (restored_emb_a * restored_emb_b).sum(dim=1)
        weights, gate_logits = self.reliability_head(
            original_a,
            original_b,
            restored_emb_a,
            restored_emb_b,
            original_score,
            restored_score,
            severity_a,
            severity_b,
        )
        fused_score = weights[:, 0] * original_score + weights[:, 1] * restored_score
        return PairOutput(
            original_score=original_score,
            restored_score=restored_score,
            fused_score=fused_score,
            weights=weights,
            gate_logits=gate_logits,
        )


def strip_verifier_state(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Drop the frozen-verifier weights baked into saved ROAR checkpoints.

    ROAR checkpoints store the full pipeline including the verifier they were
    trained against (``verifier.*`` keys, 257 of 305). The verifier is always
    loaded separately from the config at its pinned tag, so those keys must
    never overwrite it: doing so silently rolls the verifier back to the
    version that was frozen when the ROAR checkpoint was trained.
    """
    return {
        key: value
        for key, value in state_dict.items()
        if not key.startswith("verifier.")
    }
