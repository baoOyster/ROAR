"""Losses for identity-preserving occlusion restoration and gated fusion."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class RestorationLossWeights:
    """Scalar weights for the ROAR restoration objective."""

    visible: float = 1.0
    identity: float = 0.5
    masked: float = 0.0
    mask: float = 0.5
    severity: float = 0.1
    adversarial: float = 0.0


def visible_l1(restored: Tensor, clean: Tensor, mask: Tensor) -> Tensor:
    """L1 reconstruction restricted to the visible (unoccluded) pixels."""
    if restored.shape != clean.shape:
        raise ValueError("restored and clean must have the same shape")
    if (
        mask.ndim != 4
        or mask.shape[0] != restored.shape[0]
        or mask.shape[1] != 1
        or mask.shape[-2:] != restored.shape[-2:]
    ):
        raise ValueError("mask must have shape (B, 1, H, W) matching the images")
    visible = 1.0 - mask
    denominator = (visible.sum() * restored.shape[1]).clamp_min(1.0)
    return ((restored - clean).abs() * visible).sum() / denominator


def masked_l1(restored: Tensor, clean: Tensor, mask: Tensor) -> Tensor:
    """L1 reconstruction restricted to the masked (occluded) pixels.

    Complements ``visible_l1``: the occluded region is otherwise supervised
    only through the identity term.
    """
    if restored.shape != clean.shape:
        raise ValueError("restored and clean must have the same shape")
    if (
        mask.ndim != 4
        or mask.shape[0] != restored.shape[0]
        or mask.shape[1] != 1
        or mask.shape[-2:] != restored.shape[-2:]
    ):
        raise ValueError("mask must have shape (B, 1, H, W) matching the images")
    denominator = (mask.sum() * restored.shape[1]).clamp_min(1.0)
    return ((restored - clean).abs() * mask).sum() / denominator


def identity_preservation_loss(
    verifier: nn.Module,
    restored: Tensor,
    clean: Tensor,
) -> Tensor:
    """Cosine identity loss through the frozen verifier.

    The clean embedding is detached; gradients reach the restorer only through
    the restored image. The verifier itself must already be frozen.
    """
    if restored.shape != clean.shape:
        raise ValueError("restored and clean must have the same shape")
    restored_embedding = verifier(restored)
    with torch.no_grad():
        clean_embedding = verifier(clean)
    return (1.0 - (restored_embedding * clean_embedding).sum(dim=1)).mean()


def mask_bce(mask_logits: Tensor, target_mask: Tensor) -> Tensor:
    """Binary cross-entropy for the predicted occlusion mask."""
    if mask_logits.shape != target_mask.shape:
        raise ValueError("mask logits and target mask must have the same shape")
    return F.binary_cross_entropy_with_logits(mask_logits, target_mask)


def severity_l1(predicted: Tensor, target: Tensor) -> Tensor:
    """L1 loss for the predicted occlusion area ratio."""
    if predicted.numel() != target.numel():
        raise ValueError("predicted and target severity must have the same element count")
    return F.l1_loss(predicted.reshape(-1), target.reshape(-1))


def adversarial_bce(real_logits: Tensor, fake_logits: Tensor) -> Tensor:
    """PatchGAN discriminator loss for real and restored images."""
    if real_logits.shape != fake_logits.shape:
        raise ValueError("real and fake discriminator logits must have the same shape")
    real_targets = torch.ones_like(real_logits)
    fake_targets = torch.zeros_like(fake_logits)
    return 0.5 * (
        F.binary_cross_entropy_with_logits(real_logits, real_targets)
        + F.binary_cross_entropy_with_logits(fake_logits, fake_targets)
    )


def generator_adversarial_bce(fake_logits: Tensor) -> Tensor:
    """Generator adversarial loss: make restored patches look real."""
    return F.binary_cross_entropy_with_logits(
        fake_logits,
        torch.ones_like(fake_logits),
    )


class RestorationLoss(nn.Module):
    """Composite ROAR restoration loss.

    ``visible`` and ``identity`` are always computed. Mask, severity, and
    adversarial terms are computed only when their inputs are supplied, so the
    same class supports ROAR-L (no GAN) and ROAR-G (optional PatchGAN).
    """

    def __init__(self, weights: RestorationLossWeights | None = None) -> None:
        super().__init__()
        self.weights = weights or RestorationLossWeights()

    def forward(
        self,
        restored: Tensor,
        clean: Tensor,
        mask: Tensor,
        verifier: nn.Module,
        *,
        mask_logits: Tensor | None = None,
        target_mask: Tensor | None = None,
        predicted_severity: Tensor | None = None,
        target_severity: Tensor | None = None,
        adversarial_logits: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        components: dict[str, Tensor] = {}
        total = restored.new_zeros(())

        visible = visible_l1(restored, clean, mask)
        components["visible"] = visible
        total = total + self.weights.visible * visible

        identity = identity_preservation_loss(verifier, restored, clean)
        components["identity"] = identity
        total = total + self.weights.identity * identity

        if self.weights.masked > 0:
            masked = masked_l1(restored, clean, mask)
            components["masked"] = masked
            total = total + self.weights.masked * masked

        if mask_logits is not None or target_mask is not None:
            if mask_logits is None or target_mask is None:
                raise ValueError("mask_logits and target_mask must be supplied together")
            mask_loss = mask_bce(mask_logits, target_mask)
            components["mask"] = mask_loss
            total = total + self.weights.mask * mask_loss

        if predicted_severity is not None or target_severity is not None:
            if predicted_severity is None:
                raise ValueError("predicted_severity is required")
            if target_severity is None:
                if target_mask is None:
                    raise ValueError("target_severity is required without target_mask")
                target_severity = target_mask.mean(dim=(1, 2, 3), keepdim=True)
            severity_loss = severity_l1(predicted_severity, target_severity)
            components["severity"] = severity_loss
            total = total + self.weights.severity * severity_loss

        if adversarial_logits is not None:
            adversarial = generator_adversarial_bce(adversarial_logits)
            components["adversarial"] = adversarial
            total = total + self.weights.adversarial * adversarial

        return total, components
