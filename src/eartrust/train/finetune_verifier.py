"""Fine-tune EdgeFace-S on ear identities, then freeze it for E0.

Training uses only the train split. The validation pair manifest selects the
best checkpoint and threshold; the test split is never read here.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from eartrust.data.identity_dataset import TRAIN_TRANSFORMS, EarIdentityDataset
from eartrust.data.manifest import (
    ImageEntry,
    PairManifest,
    SplitManifest,
    load_pair_manifest,
    load_split_manifest,
    resolve_image,
)
from eartrust.data.transforms import preprocess_image
from eartrust.eval.metrics import compute_metrics
from eartrust.models.arcface import FinetuneModel
from eartrust.models.edgeface import load_edgeface_backbone
from eartrust.paths import PROJECT_ROOT
from eartrust.paths import data_root as default_data_root


@dataclass(frozen=True, slots=True)
class FinetuneConfig:
    experiment: str
    split_manifest: Path
    val_pairs: Path
    data_root: Path | None
    output_dir: Path
    model_variant: str
    initial_checkpoint: Path | None
    embedding_dim: int
    input_size: int
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    num_workers: int
    amp: bool
    seed: int
    margin: float
    scale: float
    val_every: int
    val_batch_size: int
    limit: int | None
    val_limit: int | None
    resume: Path | None
    device: str = "auto"
    train_transform: str | None = None
    early_stopping_patience: int | None = None
    embedding_dropout: float = 0.0
    label_smoothing: float = 0.0
    extra_train_manifests: tuple[Path, ...] = ()

    @classmethod
    def from_yaml(cls, path: str | Path) -> FinetuneConfig:
        with Path(path).open(encoding="utf-8") as handle:
            data: dict[str, Any] = yaml.safe_load(handle) or {}
        try:
            model = data["model"]
            training = data["training"]
            arcface = data["arcface"]
            validation = data["validation"]
            config = cls(
                experiment=str(data["experiment"]),
                split_manifest=_resolve(data["split_manifest"]),
                val_pairs=_resolve(data["val_pairs"]),
                data_root=_resolve_optional(data.get("data_root")),
                output_dir=_resolve(data["output_dir"]),
                model_variant=str(model["variant"]),
                initial_checkpoint=_resolve_optional(model.get("checkpoint")),
                embedding_dim=int(model.get("embedding_dim", 512)),
                input_size=int(model.get("input_size", 112)),
                embedding_dropout=float(model.get("embedding_dropout", 0.0)),
                epochs=int(training.get("epochs", 12)),
                batch_size=int(training.get("batch_size", 32)),
                lr=float(training.get("lr", 1e-4)),
                weight_decay=float(training.get("weight_decay", 0.05)),
                num_workers=int(training.get("num_workers", 4)),
                amp=bool(training.get("amp", True)),
                seed=int(training.get("seed", 42)),
                device=str(training.get("device", "auto")),
                margin=float(arcface.get("margin", 0.30)),
                scale=float(arcface.get("scale", 30.0)),
                label_smoothing=float(training.get("label_smoothing", 0.0)),
                val_every=int(validation.get("every", 1)),
                val_batch_size=int(validation.get("batch_size", 64)),
                limit=_optional_int(training.get("limit")),
                val_limit=_optional_int(validation.get("limit")),
                resume=_resolve_optional(data.get("resume")),
                train_transform=training.get("train_transform"),
                early_stopping_patience=(
                    None
                    if training.get("early_stopping_patience") is None
                    else int(training["early_stopping_patience"])
                ),
                extra_train_manifests=_resolve_manifest_list(data.get("extra_train_manifests")),
            )
        except KeyError as exc:
            raise ValueError(f"missing config key: {exc}") from exc

        if config.epochs <= 0 or config.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if config.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if config.val_every <= 0 or config.val_batch_size <= 0:
            raise ValueError("validation every/batch_size must be positive")
        if config.input_size <= 0 or config.embedding_dim <= 0:
            raise ValueError("input_size and embedding_dim must be positive")
        if config.train_transform is not None and config.train_transform not in TRAIN_TRANSFORMS:
            raise ValueError(
                f"unknown train transform {config.train_transform!r}; "
                f"expected one of {sorted(TRAIN_TRANSFORMS)}"
            )
        if config.early_stopping_patience is not None and config.early_stopping_patience <= 0:
            raise ValueError("early_stopping_patience must be positive")
        if not 0.0 <= config.embedding_dropout < 1.0:
            raise ValueError("embedding_dropout must be in [0, 1)")
        if not 0.0 <= config.label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        return config


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _resolve_optional(path: Any) -> Path | None:
    return None if path is None else _resolve(path)


def _resolve_manifest_list(value: Any) -> tuple[Path, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, Path)):
        raise TypeError("extra_train_manifests must be a list of manifest paths")
    return tuple(_resolve(item) for item in value)


def _manifest_prefix(path: Path) -> str:
    return Path(path).stem.removeprefix("split_")


def _combine_train_manifests(
    manifests: list[SplitManifest],
    prefixes: list[str],
) -> SplitManifest:
    """Union the train splits of several manifests, prefixing identities."""
    entries: list[ImageEntry] = []
    by_image: dict[str, ImageEntry] = {}
    for manifest, prefix in zip(manifests, prefixes, strict=True):
        for entry in manifest.entries("train"):
            renamed = ImageEntry(entry.image, f"{prefix}:{entry.identity}", "train")
            if renamed.image in by_image:
                raise ValueError(f"duplicate train image across manifests: {renamed.image!r}")
            entries.append(renamed)
            by_image[renamed.image] = renamed
    images = tuple(entries)
    return SplitManifest(
        images=images,
        by_image=by_image,
        by_split={"train": images, "val": (), "test": ()},
        identities={
            "train": frozenset(entry.identity for entry in images),
            "val": frozenset(),
            "test": frozenset(),
        },
    )


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    result = int(value)
    if result <= 0:
        raise ValueError("limit must be positive")
    return result


def _evals_without_improvement(history: list[dict[str, Any]]) -> int:
    """Count validation checks since the best val EER (for resume)."""
    best = float("inf")
    count = 0
    for row in history:
        eer = row.get("val_eer")
        if eer is None:
            continue
        if float(eer) < best:
            best = float(eer)
            count = 0
        else:
            count += 1
    return count


def _best_epoch(history: list[dict[str, Any]]) -> int | None:
    rows = [row for row in history if row.get("val_eer") is not None]
    if not rows:
        return None
    return int(min(rows, key=lambda row: float(row["val_eer"]))["epoch"]) + 1


def _resolve_data_root(config: FinetuneConfig) -> Path:
    root = config.data_root if config.data_root is not None else default_data_root()
    return root.expanduser().resolve()


def _resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _embed_paths(
    paths: list[str],
    model: FinetuneModel,
    data_root: Path,
    input_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    unique = sorted(set(paths))
    embeddings: dict[str, torch.Tensor] = {}
    for start in range(0, len(unique), batch_size):
        batch_paths = unique[start : start + batch_size]
        arrays = [
            preprocess_image(resolve_image(data_root, path), size=input_size)
            for path in batch_paths
        ]
        batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        batch = batch.to(device=device, dtype=torch.float32).div_(255.0)
        with torch.inference_mode():
            batch_embeddings = model.embed(batch).detach().cpu()
        for path, embedding in zip(batch_paths, batch_embeddings, strict=True):
            embeddings[path] = embedding
    return embeddings


def _limit_pairs(manifest: PairManifest, limit: int) -> PairManifest:
    """Keep a validation subset with both classes (used for local smoke runs)."""
    if limit >= len(manifest):
        return manifest
    genuine = [pair for pair in manifest.pairs if pair.label == 1]
    impostor = [pair for pair in manifest.pairs if pair.label == 0]
    if not genuine or not impostor:
        raise ValueError("validation manifest must contain both pair classes")
    genuine_count = min(len(genuine), max(1, limit // 2))
    impostor_count = min(len(impostor), max(1, limit - genuine_count))
    return PairManifest(
        "val",
        tuple(genuine[:genuine_count] + impostor[:impostor_count]),
    )


def _pair_metrics(
    manifest: PairManifest,
    model: FinetuneModel,
    data_root: Path,
    input_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    paths = [path for pair in manifest.pairs for path in (pair.path_a, pair.path_b)]
    embeddings = _embed_paths(paths, model, data_root, input_size, batch_size, device)
    scores = []
    labels = []
    for pair in manifest.pairs:
        score = (embeddings[pair.path_a] * embeddings[pair.path_b]).sum()
        scores.append(float(score))
        labels.append(pair.label)
    return compute_metrics(scores, labels)


def _save_state(
    path: Path,
    model: FinetuneModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_eer: float,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    history: list[dict[str, Any]],
    loader_generator: torch.Generator,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": model.backbone.state_dict(),
            "arcface": model.arcface.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
            "loader_rng": loader_generator.get_state(),
            # torchvision transforms draw from the global torch RNG, so it
            # must be restored too for augmentations to replay exactly.
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            # lr for the next epoch: ``scheduler.load_state_dict`` restores the
            # schedule's position but not the optimizer's lr, so it is set
            # explicitly on resume.
            "next_lr": optimizer.param_groups[0]["lr"],
            "epoch": epoch,
            "best_val_eer": best_val_eer,
        },
        path,
    )


def _write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")


def train_finetune(config: FinetuneConfig) -> dict[str, Any]:
    data_root = _resolve_data_root(config)
    device = _resolve_device(config.device)
    _seed_everything(config.seed)

    split_manifest = load_split_manifest(config.split_manifest)
    train_manifests = [split_manifest]
    train_prefixes = [_manifest_prefix(config.split_manifest)]
    for extra in config.extra_train_manifests:
        train_manifests.append(load_split_manifest(extra, require_all_splits=False))
        train_prefixes.append(_manifest_prefix(extra))
    train_manifest = (
        split_manifest
        if len(train_manifests) == 1
        else _combine_train_manifests(train_manifests, train_prefixes)
    )
    train_dataset = EarIdentityDataset(
        train_manifest,
        data_root,
        image_size=config.input_size,
        transform=None,
        limit=config.limit,
        seed=config.seed,
        train_transform=config.train_transform,
    )
    loader_generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(train_dataset) >= config.batch_size,
        persistent_workers=config.num_workers > 0,
        generator=loader_generator,
    )

    val_manifest = load_pair_manifest(
        config.val_pairs,
        split_manifest,
        "val",
        data_root=data_root,
        check_files=False,
    )
    if config.val_limit is not None:
        val_manifest = _limit_pairs(val_manifest, config.val_limit)

    backbone = load_edgeface_backbone(
        variant=config.model_variant,
        checkpoint=config.initial_checkpoint,
    )
    model = FinetuneModel(
        backbone,
        embedding_dim=config.embedding_dim,
        num_classes=train_dataset.num_identities,
        input_size=config.input_size,
        margin=config.margin,
        scale=config.scale,
        embedding_dropout=config.embedding_dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(config.epochs, 1),
    )
    amp_enabled = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 0
    best_val_eer = float("inf")
    history: list[dict[str, Any]] = []
    if config.resume is not None:
        state = torch.load(config.resume, map_location="cpu", weights_only=True)
        start_epoch = int(state["epoch"]) + 1
        if "history" in state:
            # The checkpoint is the source of truth for completed epochs.
            history = [row for row in state["history"] if int(row["epoch"]) < start_epoch]
        if "loader_rng" in state:
            loader_generator.set_state(state["loader_rng"])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        model.backbone.load_state_dict(state["backbone"])
        model.arcface.load_state_dict(state["arcface"])
        optimizer.load_state_dict(state["optimizer"])
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(device)
        best_val_eer = float(state.get("best_val_eer", best_val_eer))
        if "scheduler" in state:
            # Restore the saved schedule exactly. CosineAnnealingLR derives its
            # progress from epochs already stepped, so rebuilding it from a
            # different ``epochs`` value would change the lr trajectory.
            scheduler.load_state_dict(state["scheduler"])
            for group in optimizer.param_groups:
                group["lr"] = float(state["next_lr"])
        else:
            # Checkpoints written before the scheduler was saved: reproduce the
            # old behaviour (step once per completed epoch).
            for _ in range(start_epoch):
                scheduler.step()

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2, default=str)
        handle.write("\n")

    evals_without_improvement = _evals_without_improvement(history)
    stopped_early = False
    metrics: dict[str, Any] = {
        "experiment": config.experiment,
        "best_val_eer": best_val_eer,
        "best_epoch": _best_epoch(history),
        "epochs": config.epochs,
        "completed_epochs": len(history),
        "early_stopped": stopped_early,
        "history": history,
        "device": str(device),
        "num_identities": train_dataset.num_identities,
        "num_train_images": len(train_dataset),
    }

    if (
        config.early_stopping_patience is not None
        and evals_without_improvement >= config.early_stopping_patience
    ):
        stopped_early = True
        metrics["early_stopped"] = True
        print(
            "early stopping condition already met "
            f"({evals_without_improvement} validation checks without improvement); "
            "nothing to train"
        )
        return metrics

    for epoch in range(start_epoch, config.epochs):
        epoch_started = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_images = 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images, labels)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * images.shape[0]
            total_images += images.shape[0]
        scheduler.step()

        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_images, 1),
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        if (epoch + 1) % config.val_every == 0 or epoch == config.epochs - 1:
            model.eval()
            val_metrics = _pair_metrics(
                val_manifest,
                model,
                data_root,
                config.input_size,
                config.val_batch_size,
                device,
            )
            record["val_eer"] = val_metrics["eer"]
            record["val_roc_auc"] = val_metrics["roc_auc"]
            improved = val_metrics["eer"] < best_val_eer
            if improved:
                best_val_eer = val_metrics["eer"]
                torch.save(
                    model.backbone.state_dict(),
                    output_dir / "best_backbone.pt",
                )
            evals_without_improvement = 0 if improved else evals_without_improvement + 1
        history.append(record)
        print(
            f"epoch {epoch + 1}/{config.epochs} "
            f"loss={record['train_loss']:.4f} "
            f"val_eer={record.get('val_eer', float('nan')):.4f} "
            f"lr={record['lr']:.2e} "
            f"best={best_val_eer:.4f} "
            f"secs={record['epoch_seconds']:.0f}"
        )
        _save_state(
            output_dir / "last_state.pt",
            model,
            optimizer,
            epoch,
            best_val_eer,
            scheduler,
            history,
            loader_generator,
        )
        # Rewrite after every epoch so a disconnect never loses the history.
        should_stop = (
            config.early_stopping_patience is not None
            and evals_without_improvement >= config.early_stopping_patience
        )
        if should_stop:
            stopped_early = True
        metrics.update(
            {
                "best_val_eer": best_val_eer,
                "best_epoch": _best_epoch(history),
                "completed_epochs": len(history),
                "early_stopped": stopped_early,
                "history": history,
            }
        )
        _write_metrics(output_dir / "metrics.json", metrics)
        if should_stop:
            print(
                f"early stopping at epoch {epoch + 1}: no val EER improvement for "
                f"{evals_without_improvement} validation checks"
            )
            break

    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/train/finetune_edgeface_ear.yaml",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)

    config = FinetuneConfig.from_yaml(args.config)
    overrides: dict[str, Any] = {}
    if args.limit is not None:
        overrides["limit"] = args.limit
    if args.val_limit is not None:
        overrides["val_limit"] = args.val_limit
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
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

    metrics = train_finetune(config)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
