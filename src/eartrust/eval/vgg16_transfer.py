"""VGG16 transfer adapter for ROAR evaluation.

Lets ``run_roar`` evaluate the trained ROAR stack on the reproduced VGG16
baseline (Ramos-Cooper et al., Sensors 2022) instead of EdgeFace-S. The
adapter wraps ``VGG16Ear`` so it satisfies the verifier contract used by
``ROARPipeline``:

- ``__call__(images)`` returns L2-normalized embeddings,
- the model stays in eval mode with gradients disabled,
- input is float32 in [0, 1] with shape (B, 3, 112, 112) — the same shared
  preprocessing pipeline as every other eartrust eval (no ImageNet mean
  shift; the baseline was trained with the same protocol).
"""

from __future__ import annotations

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch import nn

from eartrust.models.roar import ROARPipeline


class VGG16VerifierAdapter(nn.Module):
    """Frozen VGG16 verifier matching the EdgeFaceVerifier call contract."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> VGG16VerifierAdapter:
        super().train(False)
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.embed(images)


def _load_vgg16(config, device: torch.device) -> nn.Module:
    """Load the frozen VGG16 baseline from an ROAREvalConfig-shaped config.

    Reads ``verifier.*`` (repo/file/revision) instead of the
    BaselineEvalConfig field names used by ``run_baseline._load_model``.
    """
    from eartrust.train.baseline_vgg16 import VGG16Ear

    model = VGG16Ear(
        embedding_dim=int(getattr(config, "embedding_dim", 512)),
        dropout=0.5,
        input_size=config.input_size,
    )
    repo = getattr(config, "verifier_repo", None)
    filename = getattr(config, "verifier_file", None) or "vgg16_bn_ear.pt"
    revision = getattr(config, "verifier_revision", None)
    if repo is None:
        raise ValueError("verifier.repo or a local checkpoint is required")
    from huggingface_hub import hf_hub_download

    checkpoint = Path(
        hf_hub_download(repo_id=repo, filename=filename, revision=revision)
    )
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device)


def load_roar_pipeline_with_vgg16(
    config,
    device: torch.device,
) -> tuple[ROARPipeline, VGG16VerifierAdapter]:
    """Build a ROAR pipeline whose verifier is the frozen VGG16 baseline.

    Loads the VGG16 checkpoint from ``config.verifier`` (repo/file/revision)
    and the trained ROAR stack from ``config.roar`` (repo/file/revision),
    swapping in the VGG16 verifier.
    """
    from eartrust.models.roar import ROARConfig

    from .run_roar import _strip_module_prefix

    vgg = _load_vgg16(config, device)
    verifier = VGG16VerifierAdapter(vgg).to(device)

    architecture = ROARConfig(input_size=config.input_size)
    pipeline = ROARPipeline.from_config(architecture, verifier)

    if config.roar_checkpoint is None:
        if config.roar_repo is None:
            raise ValueError("roar checkpoint or repo must be set")
        checkpoint = Path(
            hf_hub_download(
                repo_id=config.roar_repo,
                filename=config.roar_file or "roar_v1.pt",
                revision=config.roar_revision,
            )
        )
    else:
        checkpoint = config.roar_checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state_dict = state.get("pipeline", state)
    # The Colab ROAR checkpoint carries the EdgeFace-S verifier inside the
    # pipeline; the adapter pipeline already holds the VGG16 verifier, so
    # drop the stored verifier subtree and keep only the trainable parts.
    trainable_state = {
        key: value
        for key, value in _strip_module_prefix(state_dict).items()
        if not key.startswith("verifier.")
    }
    pipeline.load_state_dict(trainable_state, strict=False)
    pipeline.eval()
    for parameter in pipeline.parameters():
        parameter.requires_grad_(False)
    return pipeline.to(device), verifier
