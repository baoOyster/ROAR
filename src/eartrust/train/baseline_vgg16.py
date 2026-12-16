"""Reproduce the VGG16/VGGEar ear baseline from Ramos-Cooper et al. (Sensors 2022).

The paper fine-tunes ImageNet-pretrained VGG16 and VGGFace-pretrained "VGGEar"
models on the 600-identity train split of VGGFace-Ear, then evaluates open-set
recognition on the 60-identity test set with cosine similarity over the
4096-dim (or 2622-dim) penultimate features.

This module reuses the frozen protocol splits and the ArcFace-style metric
head for training stability, but keeps the paper's optimizer, epochs, and
augmentation regime. Two embedding modes are supported:

- ``512``: L2-normalized projection head, directly comparable with the
  EdgeFace-S verification protocol (cosine, EER/TAR/AUC).
- ``2622``: paper's penultimate layer, used to compare published Rank-1/CMC
  numbers.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image, ImageEnhance
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from eartrust.data.manifest import (
    ImageEntry,
    load_pair_manifest,
    load_split_manifest,
    resolve_image,
)
from eartrust.data.transforms import load_rgb, preprocess_pil
from eartrust.eval.metrics import compute_metrics
from eartrust.models.arcface import ArcMarginProduct
from eartrust.paths import PROJECT_ROOT
from eartrust.paths import data_root as default_data_root


@dataclass(frozen=True, slots=True)
class BaselineConfig:
    experiment: str
    split_manifest: Path
    val_pairs: Path
    data_root: Path | None
    output_dir: Path
    backbone: str
    pretrained: str
    embedding_dim: int
    input_size: int
    dropout: float
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    momentum: float
    num_workers: int
    amp: bool
    seed: int
    device: str
    limit: int | None
    val_every: int
    val_batch_size: int
    val_limit: int | None
    resume: Path | None

    @classmethod
    def from_yaml(cls, path: str | Path) -> BaselineConfig:
        with Path(path).open(encoding="utf-8") as handle:
            data: dict[str, Any] = yaml.safe_load(handle) or {}
        try:
            model = data["model"]
            training = data["training"]
            validation = data["validation"]
            config = cls(
                experiment=str(data["experiment"]),
                split_manifest=_resolve(data["split_manifest"]),
                val_pairs=_resolve(data["val_pairs"]),
                data_root=_resolve_optional(data.get("data_root")),
                output_dir=_resolve(data["output_dir"]),
                backbone=str(model.get("backbone", "vgg16_bn")),
                pretrained=str(model.get("pretrained", "imagenet")),
                embedding_dim=int(model.get("embedding_dim", 512)),
                input_size=int(model.get("input_size", 112)),
                dropout=float(model.get("dropout", 0.5)),
                epochs=int(training.get("epochs", 50)),
                batch_size=int(training.get("batch_size", 64)),
                lr=float(training.get("lr", 1e-3)),
                weight_decay=float(training.get("weight_decay", 5e-4)),
                momentum=float(training.get("momentum", 0.9)),
                num_workers=int(training.get("num_workers", 4)),
                # AMP is disabled by default for this baseline: VGG16's
                # average-pool path produced fp16 NaN gradients on CUDA.
                amp=bool(training.get("amp", False)),
                seed=int(training.get("seed", 42)),
                device=str(training.get("device", "auto")),
                limit=_optional_int(training.get("limit")),
                val_every=int(validation.get("every", 1)),
                val_batch_size=int(validation.get("batch_size", 64)),
                val_limit=_optional_int(validation.get("limit")),
                resume=_resolve_optional(data.get("resume")),
            )
        except KeyError as exc:
            raise ValueError(f"missing config key: {exc}") from exc
        if config.epochs <= 0 or config.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if not 0.0 < config.lr:
            raise ValueError("lr must be positive")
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


class VGG16Ear(nn.Module):
    """ImageNet VGG16-BN with the paper's dense head and a projection layer.

    The penultimate 4096-d layer is exposed as ``features4096``. When
    ``embedding_dim`` is 2622 the original paper layer is returned directly;
    otherwise a linear projection to ``embedding_dim`` (default 512) makes the
    embedding compatible with the EdgeFace-S cosine protocol.
    """

    def __init__(self, embedding_dim: int, dropout: float, input_size: int) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if input_size <= 0:
            raise ValueError("input_size must be positive")
        import torchvision

        vgg = torchvision.models.vgg16_bn(
            weights=torchvision.models.VGG16_BN_Weights.IMAGENET1K_V1
            if embedding_dim != 2622
            else None
        )
        self.features = vgg.features
        self.avgpool = vgg.avgpool
        self.features4096 = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        if embedding_dim == 2622:
            self.embedding = nn.Linear(4096, 2622)
        else:
            self.embedding = nn.Sequential(
                nn.Linear(4096, 2622),
                nn.Linear(2622, embedding_dim),
            )
        self.embedding_dim = embedding_dim
        self.input_size = input_size

    def embed(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape (B, 3, H, W)")
        if tuple(images.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError(f"expected {self.input_size}x{self.input_size} images")
        x = self.features(images)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.features4096(x)
        x = self.embedding(x)
        return F.normalize(x, dim=1)

    def forward(self, images: Tensor, labels: Tensor, head: ArcMarginProduct) -> Tensor:
        return head(self.embed(images), labels)


class TrainAugment:
    """Paper augmentation: scale/translate/rotate, brightness, vertical flip."""

    def __call__(self, image: Image.Image, rng: random.Random) -> Image.Image:
        w, h = image.size
        scale_x = rng.uniform(0.8, 1.2)
        scale_y = rng.uniform(0.8, 1.2)
        tx = rng.uniform(-0.2, 0.2) * w
        ty = rng.uniform(-0.1, 0.1) * h
        rotation = rng.uniform(-15.0, 15.0)
        image = image.transform(
            (w, h),
            Image.AFFINE,
            (1.0 / scale_x, 0.0, -tx / w, 0.0, 1.0 / scale_y, -ty / h),
            resample=Image.BILINEAR,
            fillcolor=(0, 0, 0),
        ).rotate(rotation, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        if rng.random() < 0.5:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
        brightness = rng.uniform(0.8, 1.2)
        contrast = rng.uniform(0.8, 1.2)
        mean = tuple(int(channel) for channel in image.resize((1, 1), Image.BILINEAR).getpixel((0, 0)))
        image = Image.blend(
            Image.new("RGB", image.size, mean),
            image,
            brightness,
        )
        image = ImageEnhance.Contrast(image).enhance(contrast)
        return image


class IdentityDataset(Dataset):
    """Identity-labelled images of one split with optional augmentation."""

    def __init__(
        self,
        entries: tuple[ImageEntry, ...],
        data_root: Path,
        input_size: int,
        augment: bool,
        seed: int = 42,
    ) -> None:
        if not entries:
            raise ValueError("entries must not be empty")
        self.entries = entries
        self.data_root = data_root
        self.input_size = input_size
        self.augment = augment
        self._augmenter = TrainAugment()
        self._rng = random.Random(seed)

        identities = sorted({entry.identity for entry in entries})
        if len(identities) < 2:
            raise ValueError("dataset requires at least two identities")
        self.identity_to_index = {
            identity: index for index, identity in enumerate(identities)
        }

    @property
    def num_identities(self) -> int:
        return len(self.identity_to_index)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        entry = self.entries[index]
        image = load_rgb(resolve_image(self.data_root, entry.image))
        if self.augment:
            image = self._augmenter(image, self._rng)
        tensor = _to_tensor(preprocess_pil(image, size=self.input_size))
        return tensor, self.identity_to_index[entry.identity]


def _to_tensor(image: np.ndarray) -> Tensor:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {image.shape}")
    array = np.ascontiguousarray(image, dtype=np.uint8)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


def _limit_entries(
    entries: tuple[ImageEntry, ...], limit: int | None, seed: int
) -> tuple[ImageEntry, ...]:
    if limit is None:
        return entries
    if limit > len(entries):
        raise ValueError(f"limit={limit} exceeds split size {len(entries)}")
    return tuple(random.Random(seed).sample(entries, limit))


def _balance_val_entries(
    entries: tuple[ImageEntry, ...], per_class: int = 80, seed: int = 42
) -> tuple[ImageEntry, ...]:
    """Take at most ``per_class`` images per identity for validation."""
    by_identity: dict[str, list[ImageEntry]] = {}
    for entry in entries:
        by_identity.setdefault(entry.identity, []).append(entry)
    rng = random.Random(seed)
    picked: list[ImageEntry] = []
    for identity in sorted(by_identity):
        group = sorted(by_identity[identity], key=lambda e: e.image)
        picked.extend(group[: min(per_class, len(group))])
    rng.shuffle(picked)
    return tuple(picked)


def _resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _embed_dataset(
    dataset: Dataset,
    model: VGG16Ear,
    batch_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    embeddings: list[Tensor] = []
    labels: list[Tensor] = []
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            embeddings.append(model.embed(images).cpu())
            labels.append(targets)
    return torch.cat(embeddings), torch.cat(labels)


def _iter_pairs(
    manifest_path: Path, split_manifest: Any, data_root: Path, split: str
) -> Iterator[tuple[Tensor, Tensor, int]]:
    pair_manifest = load_pair_manifest(
        manifest_path,
        split_manifest,
        split,
        data_root=data_root,
        check_files=False,
    )
    for pair in pair_manifest.pairs:
        image_a = _to_tensor(
            preprocess_pil(load_rgb(resolve_image(data_root, pair.path_a)), size=112)
        )
        image_b = _to_tensor(
            preprocess_pil(load_rgb(resolve_image(data_root, pair.path_b)), size=112)
        )
        yield image_a, image_b, pair.label


def _pair_eer(
    model: VGG16Ear,
    manifest_path: Path,
    split_manifest: Any,
    data_root: Path,
    batch_size: int,
    device: torch.device,
    limit: int | None,
) -> dict[str, float]:
    """Compute cosine EER/AUC over a pair manifest (single-process)."""
    scores: list[float] = []
    labels: list[int] = []
    batch_a: list[Tensor] = []
    batch_b: list[Tensor] = []

    def flush() -> None:
        if not batch_a:
            return
        images_a = torch.stack(batch_a).to(device)
        images_b = torch.stack(batch_b).to(device)
        with torch.inference_mode():
            emb_a = model.embed(images_a)
            emb_b = model.embed(images_b)
        sims = (emb_a * emb_b).sum(dim=1).cpu().tolist()
        scores.extend(sims)
        batch_a.clear()
        batch_b.clear()

    model.eval()
    for image_a, image_b, label in _iter_pairs(
        manifest_path, split_manifest, data_root, "val"
    ):
        labels.append(label)
        batch_a.append(image_a)
        batch_b.append(image_b)
        if len(batch_a) >= batch_size:
            flush()
        if limit is not None and len(labels) >= limit:
            break
    flush()
    return compute_metrics(np.asarray(scores), np.asarray(labels))


def train_baseline(config: BaselineConfig) -> dict[str, Any]:
    """Train the VGG16 ear baseline; returns the metrics payload."""
    data_root = (
        config.data_root.expanduser().resolve()
        if config.data_root is not None
        else default_data_root()
    )
    device = _resolve_device(config.device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    split_manifest = load_split_manifest(config.split_manifest)
    train_entries = _limit_entries(
        tuple(split_manifest.entries("train")), config.limit, config.seed
    )
    val_entries_all = tuple(split_manifest.entries("val"))
    # Paper: 80 validation images per identity.
    val_entries = _balance_val_entries(val_entries_all, per_class=80, seed=config.seed)
    if config.val_limit is not None:
        val_entries = _limit_entries(val_entries, config.val_limit, config.seed)

    train_dataset = IdentityDataset(
        train_entries, data_root, config.input_size, augment=True, seed=config.seed
    )
    val_dataset = IdentityDataset(
        val_entries, data_root, config.input_size, augment=False, seed=config.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(train_dataset) >= config.batch_size,
        persistent_workers=config.num_workers > 0,
        generator=torch.Generator().manual_seed(config.seed),
    )

    model = VGG16Ear(
        embedding_dim=config.embedding_dim,
        dropout=config.dropout,
        input_size=config.input_size,
    ).to(device)
    head = ArcMarginProduct(
        embedding_dim=config.embedding_dim,
        num_classes=train_dataset.num_identities,
        margin=0.30,
        scale=30.0,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        list(model.parameters()) + list(head.parameters()),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1)
    )
    amp_enabled = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2, default=str)
        handle.write("\n")

    best_val_eer = float("inf")
    history: list[dict[str, Any]] = []
    start_epoch = 0
    if config.resume is not None:
        state = torch.load(config.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(device)
        start_epoch = int(state["epoch"]) + 1
        best_val_eer = float(state.get("best_val_eer", best_val_eer))
        print(f"resumed from epoch {start_epoch} (best val EER {best_val_eer:.4f})")
    for epoch in range(start_epoch, config.epochs):
        model.train()
        total_loss = 0.0
        total_images = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images, labels, head)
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
        }
        if (epoch + 1) % config.val_every == 0 or epoch == config.epochs - 1:
            embeddings, labels = _embed_dataset(val_dataset, model, config.val_batch_size, device)
            if not torch.isfinite(embeddings).all():
                finite = torch.isfinite(embeddings).all(dim=1)
                embeddings = embeddings[finite]
                labels = labels[finite]
            sim = (embeddings @ embeddings.T).cpu().numpy()
            identity = labels.numpy()
            same = identity[:, None] == identity[None, :]
            off_diagonal = ~np.eye(len(sim), dtype=bool)
            scores = sim[off_diagonal]
            truth = same[off_diagonal].astype(np.int64)
            if len(set(truth.tolist())) < 2:
                # All-vs-all on a tiny val subset can yield a single class.
                record["val_eer"] = float("nan")
                record["val_roc_auc"] = float("nan")
            else:
                val_metrics = compute_metrics(scores, truth)
                record["val_eer"] = val_metrics["eer"]
                record["val_roc_auc"] = val_metrics["roc_auc"]
                if val_metrics["eer"] < best_val_eer:
                    best_val_eer = val_metrics["eer"]
                    torch.save(model.state_dict(), output_dir / "best_model.pt")
        history.append(record)
        print(
            f"epoch {epoch + 1}/{config.epochs} "
            f"loss={record['train_loss']:.4f} "
            f"val_eer={record.get('val_eer', float('nan')):.4f}"
        )
        torch.save(
            {
                "model": model.state_dict(),
                "head": head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_val_eer": best_val_eer,
            },
            output_dir / "last_state.pt",
        )

    metrics = {
        "experiment": config.experiment,
        "best_val_eer": best_val_eer,
        "epochs": config.epochs,
        "num_identities": train_dataset.num_identities,
        "num_train_images": len(train_dataset),
        "num_val_images": len(val_dataset),
        "history": history,
        "device": str(device),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/train/baseline_vgg16_ear.yaml",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    config = BaselineConfig.from_yaml(args.config)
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
    if overrides:
        config = replace(config, **overrides)

    metrics = train_baseline(config)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
