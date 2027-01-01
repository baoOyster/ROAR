"""Two-stage ROAR trainer: restoration first, then the reliability head.

Stage 1 trains the mask predictor and restorer with visible-region L1, the
identity-preserving loss through the frozen verifier, mask BCE, and severity
L1. The verifier is frozen throughout (protocol v1.6).

Stage 2 freezes the restoration stack and trains the reliability head on pair
labels with the fused-score objective, so weights and the gate learn when to
trust the restored image.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from eartrust.data.manifest import load_pair_manifest, load_split_manifest
from eartrust.data.occlusion import MaskSpec, full_grid, telea_prefill
from eartrust.data.restoration_pairs import RestorationPairDataset
from eartrust.eval.metrics import compute_metrics
from eartrust.eval.run_e0 import _resolve_data_root, _resolve_device
from eartrust.losses import RestorationLoss, RestorationLossWeights
from eartrust.models.edgeface import EdgeFaceVerifier
from eartrust.models.roar import (
    PatchDiscriminator,
    ROARConfig,
    ROARPipeline,
    strip_verifier_state,
)
from eartrust.paths import PROJECT_ROOT


@dataclass(frozen=True, slots=True)
class ROARTrainConfig:
    experiment: str
    split_manifest: Path
    val_pairs: Path
    test_pairs: Path
    data_root: Path | None
    output_dir: Path
    model_variant: str
    checkpoint: Path | None
    checkpoint_repo: str | None
    checkpoint_file: str | None
    checkpoint_revision: str | None
    input_size: int
    batch_size: int
    device: str
    epochs_stage1: int
    epochs_stage2: int
    lr_stage1: float
    lr_stage2: float
    weight_decay: float
    num_workers: int
    amp: bool
    seed: int
    margin: float
    scale: float
    adversarial: bool
    loss_visible: float
    loss_identity: float
    loss_mask: float
    loss_severity: float
    loss_masked: float
    loss_adversarial: float
    val_every: int
    val_batch_size: int
    val_all_specs: bool
    limit: int | None
    val_limit: int | None
    use_grid: bool
    grid_sampling: str
    spec_weights: tuple[float, ...] | None
    prefill: str
    augment: bool
    resume: Path | None

    @classmethod
    def from_yaml(cls, path: str | Path) -> ROARTrainConfig:
        with Path(path).open(encoding="utf-8") as handle:
            data: dict[str, Any] = yaml.safe_load(handle) or {}
        try:
            model = data["model"]
            training = data["training"]
            arcface = data.get("arcface", {})
            losses = data["losses"]
            validation = data["validation"]
            occlusion = data.get("occlusion", {})
            config = cls(
                experiment=str(data["experiment"]),
                split_manifest=_resolve(data["split_manifest"]),
                val_pairs=_resolve(data["val_pairs"]),
                test_pairs=_resolve(data["test_pairs"]),
                data_root=_resolve_optional(data.get("data_root")),
                output_dir=_resolve(data["output_dir"]),
                model_variant=str(model["variant"]),
                checkpoint=_resolve_optional(model.get("checkpoint")),
                checkpoint_repo=model.get("checkpoint_repo"),
                checkpoint_file=model.get("checkpoint_file"),
                checkpoint_revision=model.get("checkpoint_revision"),
                input_size=int(model.get("input_size", 112)),
                batch_size=int(training.get("batch_size", 32)),
                device=str(training.get("device", "auto")),
                epochs_stage1=int(training.get("epochs_stage1", 8)),
                epochs_stage2=int(training.get("epochs_stage2", 4)),
                lr_stage1=float(training.get("lr_stage1", 2e-4)),
                lr_stage2=float(training.get("lr_stage2", 2e-4)),
                weight_decay=float(training.get("weight_decay", 1e-4)),
                num_workers=int(training.get("num_workers", 4)),
                amp=bool(training.get("amp", True)),
                seed=int(training.get("seed", 123)),
                margin=float(arcface.get("margin", 0.30)),
                scale=float(arcface.get("scale", 30.0)),
                adversarial=bool(losses.get("adversarial", False)),
                loss_visible=float(losses.get("visible", 1.0)),
                loss_identity=float(losses.get("identity", 0.5)),
                loss_mask=float(losses.get("mask", 0.5)),
                loss_severity=float(losses.get("severity", 0.1)),
                loss_masked=float(losses.get("masked", 0.0)),
                loss_adversarial=float(losses.get("adversarial_weight", 0.01)),
                val_every=int(validation.get("every", 1)),
                val_batch_size=int(validation.get("batch_size", 64)),
                val_all_specs=bool(validation.get("all_specs", False)),
                limit=_optional_int(training.get("limit")),
                val_limit=_optional_int(validation.get("val_limit")),
                use_grid=bool(occlusion.get("use_grid", False)),
                grid_sampling=str(occlusion.get("grid_sampling", "per_epoch")),
                spec_weights=(
                    None
                    if occlusion.get("spec_weights") is None
                    else tuple(float(w) for w in occlusion["spec_weights"])
                ),
                prefill=str(occlusion.get("prefill", "black")),
                augment=bool(training.get("augment", False)),
                resume=_resolve_optional(data.get("resume")),
            )
        except KeyError as exc:
            raise ValueError(f"missing config key: {exc}") from exc
        if config.epochs_stage1 < 0 or config.epochs_stage2 < 0:
            raise ValueError("epochs must be non-negative")
        if config.batch_size <= 0 or config.val_batch_size <= 0:
            raise ValueError("batch sizes must be positive")
        if config.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if config.input_size <= 0:
            raise ValueError("input_size must be positive")
        if not 0.0 <= config.loss_identity <= 2.0:
            raise ValueError("loss_identity weight must be in [0, 2]")
        if config.prefill not in ("black", "telea"):
            raise ValueError("prefill must be 'black' or 'telea'")
        if config.grid_sampling not in ("per_epoch", "per_sample"):
            raise ValueError("grid_sampling must be 'per_epoch' or 'per_sample'")
        if config.grid_sampling == "per_sample" and not config.use_grid:
            raise ValueError("grid_sampling 'per_sample' requires occlusion.use_grid")
        if config.spec_weights is not None and config.grid_sampling != "per_sample":
            raise ValueError("spec_weights requires grid_sampling 'per_sample'")
        if config.spec_weights is not None and len(config.spec_weights) != len(
            full_grid()
        ):
            raise ValueError(
                "spec_weights must list all 12 cells "
                "(rect, blob, band, multi x 0.1/0.3/0.5)"
            )
        if config.loss_masked < 0:
            raise ValueError("loss_masked weight must be non-negative")
        return config


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _resolve_optional(path: Any) -> Path | None:
    return None if path is None else _resolve(path)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    result = int(value)
    if result <= 0:
        raise ValueError("limit must be positive")
    return result


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _limit_pairs(manifest, limit: int | None):
    if limit is None or limit >= len(manifest):
        return manifest
    genuine = [pair for pair in manifest.pairs if pair.label == 1]
    impostor = [pair for pair in manifest.pairs if pair.label == 0]
    if not genuine or not impostor:
        raise ValueError("pair manifest must contain both classes")
    genuine_count = min(len(genuine), max(1, limit // 2))
    impostor_count = min(len(impostor), max(1, limit - genuine_count))
    from eartrust.data.manifest import PairManifest

    return PairManifest(
        manifest.split,
        tuple(genuine[:genuine_count] + impostor[:impostor_count]),
    )


def _load_resume_pipeline(pipeline: ROARPipeline, resume_state: dict[str, Any]) -> None:
    """Load a ROAR resume checkpoint without overwriting the config verifier.

    Saved ROAR checkpoints embed the verifier they were trained with
    (``verifier.*`` keys). The trainer now freezes the verifier read from the
    model config, so those baked keys must be dropped on resume -- loading
    them silently rolls the verifier back to the old weights.
    """
    state_dict = resume_state.get("pipeline", resume_state)
    missing, unexpected = pipeline.load_state_dict(
        strip_verifier_state(state_dict), strict=False
    )
    if unexpected:
        raise ValueError(f"unexpected resume keys: {unexpected[:5]}")
    non_verifier_missing = [
        key for key in missing if not key.startswith("verifier.")
    ]
    if non_verifier_missing:
        raise ValueError(
            f"resume checkpoint missing keys: {non_verifier_missing[:5]}"
        )


def _stage2_head_loss(
    pipeline: ROARPipeline,
    emb_enroll: torch.Tensor,
    emb_probe_original: torch.Tensor,
    emb_probe_restored: torch.Tensor,
) -> torch.Tensor:
    """Ranking loss that trains the reliability head on genuine/impostor pairs.

    Each training image gives three verifier embeddings: clean enrollment,
    occluded probe (original branch), and restored probe. Genuine pairs use
    the image's own enrollment; impostor pairs use a permuted enrollment from
    the same batch. The head learns (w_orig, w_restored) so that
    ``fused = w_orig * original_score + w_restored * restored_score``
    separates genuine from impostor pairs.
    """
    batch_size = emb_enroll.shape[0]
    perm = torch.randperm(batch_size, device=emb_enroll.device)
    emb_enroll_impostor = emb_enroll[perm]

    original_genuine = (emb_enroll * emb_probe_original).sum(dim=1)
    restored_genuine = (emb_enroll * emb_probe_restored).sum(dim=1)
    original_impostor = (emb_enroll_impostor * emb_probe_original).sum(dim=1)
    restored_impostor = (emb_enroll_impostor * emb_probe_restored).sum(dim=1)

    weights_g, _gate_g = pipeline.reliability_head(
        emb_enroll,
        emb_probe_original,
        emb_enroll,
        emb_probe_restored,
        original_genuine,
        restored_genuine,
        severity_a=None,
        severity_b=None,
    )
    weights_i, _gate_i = pipeline.reliability_head(
        emb_enroll_impostor,
        emb_probe_original,
        emb_enroll_impostor,
        emb_probe_restored,
        original_impostor,
        restored_impostor,
        severity_a=None,
        severity_b=None,
    )

    fused_genuine = (
        weights_g[:, 0] * original_genuine + weights_g[:, 1] * restored_genuine
    )
    fused_impostor = (
        weights_i[:, 0] * original_impostor + weights_i[:, 1] * restored_impostor
    )
    return torch.nn.functional.softplus(
        8.0 * (fused_impostor - fused_genuine + 0.1)
    ).mean()


def _spec_pool(config: ROARTrainConfig) -> tuple[MaskSpec, ...]:
    if config.use_grid:
        return full_grid()
    # Training uses one representative cell by default; the full grid is a
    # curriculum option (each epoch samples a different cell).
    return (MaskSpec("rect", 0.30),)


def _epoch_spec(
    config: ROARTrainConfig,
    specs: tuple[MaskSpec, ...],
    epoch: int,
    rng: random.Random,
) -> MaskSpec:
    if config.use_grid and len(specs) > 1:
        return specs[epoch % len(specs)]
    return specs[0]


def _embed_from_arrays(
    verifier: nn.Module,
    arrays: list[np.ndarray],
    device: torch.device,
) -> torch.Tensor:
    tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
    tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
    with torch.inference_mode():
        return verifier(tensor).detach().cpu()


def _val_metrics(
    pipeline: ROARPipeline,
    manifest,
    data_root: Path,
    input_size: int,
    batch_size: int,
    device: torch.device,
    prefill: str = "black",
    specs: tuple[MaskSpec, ...] = (MaskSpec("rect", 0.30),),
) -> dict[str, float]:
    from eartrust.data.manifest import resolve_image
    from eartrust.data.occlusion import compose, occlusion_mask
    from eartrust.data.transforms import preprocess_image

    enrollment_emb: dict[str, torch.Tensor] = {}
    probe_emb: dict[str, torch.Tensor] = {}
    paths = sorted({pair.path_a for pair in manifest.pairs})
    arrays = [
        preprocess_image(resolve_image(data_root, path), size=input_size) for path in paths
    ]
    for start in range(0, len(arrays), batch_size):
        chunk = arrays[start : start + batch_size]
        chunk_paths = paths[start : start + batch_size]
        emb = _embed_from_arrays(pipeline.verifier, chunk, device)
        for path, vector in zip(chunk_paths, emb, strict=True):
            enrollment_emb[path] = vector

    probe_paths = sorted({pair.path_b for pair in manifest.pairs})
    result: dict[str, float] = {}
    variant_eers: dict[str, list[float]] = {
        "original": [],
        "restored": [],
        "fused": [],
    }
    for spec in specs:
        probe_emb: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.inference_mode():
            for start in range(0, len(probe_paths), batch_size):
                chunk_paths = probe_paths[start : start + batch_size]
                occluded_arrays = []
                for path in chunk_paths:
                    image = preprocess_image(
                        resolve_image(data_root, path), size=input_size
                    )
                    mask = occlusion_mask(
                        path, spec.occlusion_type, spec.severity, *image.shape[:2]
                    )
                    if prefill == "telea":
                        occluded_arrays.append(telea_prefill(image, mask))
                    else:
                        occluded_arrays.append(compose(image, mask, fill_value=0.0))
                occluded = _embed_from_arrays(
                    pipeline.verifier, occluded_arrays, device
                )
                restored = pipeline.restore(
                    torch.from_numpy(np.stack(occluded_arrays)).permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32)
                    .div_(255.0)
                )
                restored_emb = pipeline.verifier(restored.restored).detach().cpu()
                for index, path in enumerate(chunk_paths):
                    probe_emb[path] = (occluded[index], restored_emb[index])

            scores = {"original": [], "restored": [], "fused": []}
            labels = []
            for pair in manifest.pairs:
                enrollment = enrollment_emb[pair.path_a]
                occluded, restored = probe_emb[pair.path_b]
                original_score = float((enrollment * occluded).sum())
                restored_score = float((enrollment * restored).sum())
                weights, _gate = pipeline.reliability_head(
                    enrollment.unsqueeze(0).to(device),
                    torch.zeros_like(enrollment).unsqueeze(0).to(device),
                    restored.unsqueeze(0).to(device),
                    torch.zeros_like(restored).unsqueeze(0).to(device),
                    torch.tensor([original_score], device=device),
                    torch.tensor([restored_score], device=device),
                )
                fused = (
                    weights[0, 0].item() * original_score
                    + weights[0, 1].item() * restored_score
                )
                scores["original"].append(original_score)
                scores["restored"].append(restored_score)
                scores["fused"].append(fused)
                labels.append(pair.label)

            for name, values in scores.items():
                metrics = compute_metrics(values, labels)
                result[f"{spec.label}_{name}_eer"] = metrics["eer"]
                result[f"{spec.label}_{name}_roc_auc"] = metrics["roc_auc"]
                variant_eers[name].append(metrics["eer"])
    for name, values in variant_eers.items():
        result[f"macro_{name}_eer"] = float(np.mean(values))
    return result


def _write_history(output_dir: Path, history: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_dir / "history.json.tmp"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2, default=str)
        handle.write("\n")
    temporary.replace(output_dir / "history.json")


def _save_state(
    path: Path,
    pipeline: ROARPipeline,
    stage: int,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    best: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "pipeline": pipeline.state_dict(),
            "optimizer": optimizer.state_dict(),
            "stage": stage,
            "epoch": epoch,
            "best": best,
        },
        path,
    )


def train_roar(config: ROARTrainConfig) -> dict[str, Any]:
    data_root = _resolve_data_root_from(config)
    device = _resolve_device(config.device)
    _seed_everything(config.seed)

    split_manifest = load_split_manifest(config.split_manifest)
    verifier = EdgeFaceVerifier.from_pretrained(
        config.model_variant,
        checkpoint=config.checkpoint,
        repo_id=config.checkpoint_repo,
        filename=config.checkpoint_file,
        revision=config.checkpoint_revision,
    ).to(device)
    roar_config = ROARConfig(
        input_size=config.input_size,
        embedding_dim=512,
    )
    pipeline = ROARPipeline.from_config(roar_config, verifier).to(device)
    loss_weights = RestorationLossWeights(
        visible=config.loss_visible,
        identity=config.loss_identity,
        masked=config.loss_masked,
        mask=config.loss_mask,
        severity=config.loss_severity,
        adversarial=config.loss_adversarial if config.adversarial else 0.0,
    )
    restoration_loss = RestorationLoss(loss_weights)

    discriminator: PatchDiscriminator | None = None
    disc_optimizer: torch.optim.Optimizer | None = None
    if config.adversarial:
        discriminator = PatchDiscriminator().to(device)
        disc_optimizer = torch.optim.AdamW(
            discriminator.parameters(),
            lr=config.lr_stage1,
            weight_decay=config.weight_decay,
        )

    specs = _spec_pool(config)
    stage1_params = [
        parameter
        for parameter in list(pipeline.mask_predictor.parameters())
        + list(pipeline.restorer.parameters())
    ]
    optimizer1 = torch.optim.AdamW(
        stage1_params,
        lr=config.lr_stage1,
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and device.type == "cuda")

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2, default=str)
        handle.write("\n")

    start_epoch_stage1 = 0
    start_epoch_stage2 = 0
    best_val = float("inf")
    resume_state: dict[str, Any] | None = None
    if config.resume is not None:
        if not config.resume.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {config.resume}")
        resume_state = torch.load(config.resume, map_location=device)
        _load_resume_pipeline(pipeline, resume_state)
        resume_stage = int(resume_state.get("stage", 1))
        resume_epoch = int(resume_state.get("epoch", -1))
        best_val = float(resume_state.get("best", float("inf")))
        if resume_stage == 1:
            optimizer1.load_state_dict(resume_state["optimizer"])
            start_epoch_stage1 = resume_epoch + 1
            if config.epochs_stage1 == 0:
                # Head-only run: the stage-1 checkpoint supplies the trained
                # mask predictor and restorer; stage 1 has no epochs to run.
                start_epoch_stage1 = 0
        elif resume_stage == 2:
            start_epoch_stage1 = config.epochs_stage1
            start_epoch_stage2 = resume_epoch + 1
        else:
            raise ValueError(f"unknown stage in resume checkpoint: {resume_stage}")

    history: list[dict[str, Any]] = []
    history_file = output_dir / "history.json"
    if config.resume is not None and history_file.is_file():
        with history_file.open(encoding="utf-8") as handle:
            history = json.load(handle)
    val_manifest = _limit_pairs(
        load_pair_manifest(
            config.val_pairs,
            split_manifest,
            "val",
            data_root=data_root,
            check_files=False,
        ),
        config.val_limit,
    )

    for epoch in range(start_epoch_stage1, config.epochs_stage1):
        if config.grid_sampling == "per_sample":
            spec_label = "per_sample"
            dataset = RestorationPairDataset(
                split_manifest,
                str(data_root),
                spec_pool=specs,
                spec_weights=config.spec_weights,
                image_size=config.input_size,
                limit=config.limit,
                seed=config.seed + epoch,
                prefill=config.prefill,
                augment=config.augment,
            )
        else:
            spec = _epoch_spec(config, specs, epoch, random.Random(config.seed + epoch))
            spec_label = spec.label
            dataset = RestorationPairDataset(
                split_manifest,
                str(data_root),
                spec,
                image_size=config.input_size,
                limit=config.limit,
                seed=config.seed + epoch,
                prefill=config.prefill,
                augment=config.augment,
            )
        loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=config.num_workers > 0,
        )
        totals = {
            "visible": 0.0,
            "identity": 0.0,
            "masked": 0.0,
            "mask": 0.0,
            "severity": 0.0,
            "adv": 0.0,
            "count": 0,
        }
        for occluded, clean, mask in loader:
            occluded = occluded.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            optimizer1.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                output = pipeline.restore(occluded)
                loss, parts = restoration_loss(
                    output.restored.float(),
                    clean.float(),
                    mask.float(),
                    verifier,
                    mask_logits=output.mask_logits.float() if output.mask_logits is not None else None,
                    target_mask=mask.float(),
                    predicted_severity=output.severity.float() if output.severity is not None else None,
                    target_severity=None,
                )
                if config.adversarial and discriminator is not None:
                    fake_logits = discriminator(output.restored.float())
                    if "adversarial" not in parts:
                        parts["adversarial"] = torch.nn.functional.binary_cross_entropy_with_logits(
                            fake_logits,
                            torch.ones_like(fake_logits),
                        )
                        loss = loss + restoration_loss.weights.adversarial * parts["adversarial"]
            scaler.scale(loss).backward()
            scaler.step(optimizer1)
            scaler.update()
            if config.adversarial and discriminator is not None and disc_optimizer is not None:
                real_logits = discriminator(clean.float())
                fake_logits = discriminator(output.restored.float().detach())
                disc_loss = 0.5 * (
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        real_logits, torch.ones_like(real_logits)
                    )
                    + torch.nn.functional.binary_cross_entropy_with_logits(
                        fake_logits, torch.zeros_like(fake_logits)
                    )
                )
                disc_optimizer.zero_grad(set_to_none=True)
                disc_loss.backward()
                disc_optimizer.step()
            totals["count"] += occluded.shape[0]
            for key in ("visible", "identity", "masked", "mask", "severity", "adversarial"):
                if key in parts:
                    totals["adv" if key == "adversarial" else key] += float(parts[key].detach())

        record: dict[str, Any] = {
            "stage": 1,
            "epoch": epoch,
            "spec": spec_label,
            "train_visible": totals["visible"] / max(totals["count"], 1),
            "train_identity": totals["identity"] / max(totals["count"], 1),
            "train_masked": totals["masked"] / max(totals["count"], 1),
        }
        if (epoch + 1) % config.val_every == 0 or epoch == config.epochs_stage1 - 1:
            val_specs = (
                full_grid() if config.val_all_specs else (MaskSpec("rect", 0.30),)
            )
            metrics = _val_metrics(
                pipeline,
                val_manifest,
                data_root,
                config.input_size,
                config.val_batch_size,
                device,
                prefill=config.prefill,
                specs=val_specs,
            )
            record.update({f"val_{key}": value for key, value in metrics.items()})
            val_eer = metrics["macro_restored_eer"]
            if val_eer < best_val:
                best_val = val_eer
                _save_state(
                    output_dir / "best_state.pt",
                    pipeline,
                    1,
                    epoch,
                    optimizer1,
                    best_val,
                )
        history.append(record)
        _write_history(output_dir, history)
        summary = (
            f"stage1 epoch {epoch + 1}/{config.epochs_stage1} "
            f"grid={config.grid_sampling} "
            f"visible={record['train_visible']:.4f} identity={record['train_identity']:.4f} "
            f"masked={record['train_masked']:.4f}"
        )
        if "val_macro_restored_eer" in record:
            summary += f" val_macro_restored={record['val_macro_restored_eer']:.4f}"
        print(summary)
        _save_state(output_dir / "last_state.pt", pipeline, 1, epoch, optimizer1, float("inf"))

    if config.epochs_stage2 > 0:
        pipeline.mask_predictor.eval()
        for parameter in pipeline.mask_predictor.parameters():
            parameter.requires_grad_(False)
        for parameter in pipeline.restorer.parameters():
            parameter.requires_grad_(False)
        optimizer2 = torch.optim.AdamW(
            pipeline.reliability_head.parameters(),
            lr=config.lr_stage2,
            weight_decay=config.weight_decay,
        )
        if resume_state is not None and resume_state.get("stage") == 2:
            optimizer2.load_state_dict(resume_state["optimizer"])
        for epoch in range(start_epoch_stage2, config.epochs_stage2):
            spec = _epoch_spec(config, specs, epoch, random.Random(config.seed + 1000 + epoch))
            dataset = RestorationPairDataset(
                split_manifest,
                str(data_root),
                spec,
                image_size=config.input_size,
                limit=config.limit,
                seed=config.seed + 1000 + epoch,
                prefill=config.prefill,
            )
            loader = DataLoader(
                dataset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                pin_memory=device.type == "cuda",
                persistent_workers=config.num_workers > 0,
            )
            gate_loss_total = 0.0
            count = 0
            for occluded, clean, mask in loader:
                occluded = occluded.to(device, non_blocking=True)
                clean = clean.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                optimizer2.zero_grad(set_to_none=True)
                with torch.no_grad():
                    emb_enroll = verifier(clean)
                    emb_probe_original = verifier(occluded)
                    emb_probe_restored = verifier(
                        pipeline.restore(occluded).restored
                    )
                gate_loss = _stage2_head_loss(
                    pipeline, emb_enroll, emb_probe_original, emb_probe_restored
                )
                gate_loss.backward()
                optimizer2.step()
                gate_loss_total += float(gate_loss.detach())
                count += emb_enroll.shape[0]
            record2: dict[str, Any] = {
                "stage": 2,
                "epoch": epoch,
                "spec": spec.label,
                "gate_loss": gate_loss_total / max(count, 1),
            }
            history.append(record2)
            _write_history(output_dir, history)
            print(f"stage2 epoch {epoch + 1}/{config.epochs_stage2} gate_loss={record2['gate_loss']:.4f}")
            _save_state(output_dir / "last_state.pt", pipeline, 2, epoch, optimizer2, float("inf"))

    torch.save(pipeline.state_dict(), output_dir / "roar_final.pt")
    metrics_payload = {
        "experiment": config.experiment,
        "git_commit": _git_commit(),
        "history": history,
        "epochs_stage1": config.epochs_stage1,
        "epochs_stage2": config.epochs_stage2,
        "device": str(device),
        "best_val_macro_restored_eer": (
            None if best_val == float("inf") else best_val
        ),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2, default=str)
        handle.write("\n")
    return metrics_payload


def _resolve_data_root_from(config: ROARTrainConfig) -> Path:
    return _resolve_data_root(
        _E0Shim(
            split_manifest=config.split_manifest,
            data_root=config.data_root,
        )
    )


class _E0Shim:
    def __init__(self, split_manifest: Path, data_root: Path | None) -> None:
        self.split_manifest = split_manifest
        self.data_root = data_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/train/roar.yaml",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--epochs-stage1", type=int, default=None)
    parser.add_argument("--epochs-stage2", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)

    config = ROARTrainConfig.from_yaml(args.config)
    overrides: dict[str, Any] = {}
    if args.limit is not None:
        overrides["limit"] = args.limit
    if args.val_limit is not None:
        overrides["val_limit"] = args.val_limit
    if args.epochs_stage1 is not None:
        overrides["epochs_stage1"] = args.epochs_stage1
    if args.epochs_stage2 is not None:
        overrides["epochs_stage2"] = args.epochs_stage2
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.num_workers is not None:
        overrides["num_workers"] = args.num_workers
    if args.device is not None:
        overrides["device"] = args.device
    if args.output_dir is not None:
        overrides["output_dir"] = _resolve(args.output_dir)
    if args.resume is not None:
        overrides["resume"] = _resolve(args.resume)
    if overrides:
        config = replace(config, **overrides)

    payload = train_roar(config)
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
