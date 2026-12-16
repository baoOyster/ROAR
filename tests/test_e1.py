import csv
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
from PIL import Image
from torch import nn
from torch.nn import functional as F

from eartrust.eval.run_e1 import E1Config, run_e1


def _write_csv(path: Path, header: tuple[str, ...], rows: list[tuple[object, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), color).save(path, format="JPEG")


class _ColorVerifier(nn.Module):
    def forward(self, images):
        pooled = images.mean(dim=(2, 3))
        features = torch.cat((pooled, torch.ones_like(pooled[:, :1])), dim=1)
        return F.normalize(features, dim=1)


def _config(tmp_path: Path) -> E1Config:
    return E1Config(
        experiment="e1_test",
        split_manifest=tmp_path / "split.csv",
        val_pairs=tmp_path / "val_pairs.csv",
        test_pairs=tmp_path / "test_pairs.csv",
        data_root=tmp_path,
        model_variant="dummy",
        input_size=16,
        batch_size=4,
        device="cpu",
        far_targets=(0.5,),
        bootstrap_samples=10,
        seed=1,
        run_dir=tmp_path / "run",
        table_path=tmp_path / "table.csv",
        mask_bank=tmp_path / "masks",
        checkpoint=None,
        checkpoint_repo=None,
        checkpoint_file=None,
        checkpoint_revision=None,
        types=("rect", "blob"),
        severities=(0.3, 0.5),
        save_masks=True,
    )


def _write_manifests(tmp_path: Path) -> None:
    split_rows = [
        ("train/a.jpg", "idR", "train"),
        ("train/b.jpg", "idR", "train"),
        ("val/a.jpg", "idV", "val"),
        ("val/b.jpg", "idV", "val"),
        ("test/a.jpg", "idT1", "test"),
        ("test/b.jpg", "idT1", "test"),
        ("test/c.jpg", "idT2", "test"),
        ("test/d.jpg", "idT2", "test"),
    ]
    _write_csv(tmp_path / "split.csv", ("image", "identity", "split"), split_rows)
    test_pairs = [
        ("t-g", "test/a.jpg", "idT1", "test/b.jpg", "idT1", 1),
        ("t-i", "test/a.jpg", "idT1", "test/c.jpg", "idT2", 0),
    ]
    _write_csv(
        tmp_path / "test_pairs.csv",
        ("pair_id", "path_a", "identity_a", "path_b", "identity_b", "label"),
        test_pairs,
    )
    _write_csv(
        tmp_path / "val_pairs.csv",
        ("pair_id", "path_a", "identity_a", "path_b", "identity_b", "label"),
        [],
    )

    colors = {
        "train/a.jpg": (10, 10, 10),
        "train/b.jpg": (10, 10, 10),
        "val/a.jpg": (30, 30, 30),
        "val/b.jpg": (30, 30, 30),
        "test/a.jpg": (20, 20, 200),
        "test/b.jpg": (20, 20, 200),
        "test/c.jpg": (200, 200, 20),
        "test/d.jpg": (200, 200, 20),
    }
    for name, color in colors.items():
        _image(tmp_path / name, color)


def test_run_e1_masks_probes_and_writes_outputs(tmp_path: Path) -> None:
    _write_manifests(tmp_path)
    config = _config(tmp_path)

    payload = run_e1(config, verifier=_ColorVerifier())

    assert set(payload["cells"]) == {"rect_30", "rect_50", "blob_30", "blob_50"}
    assert (tmp_path / "run" / "metrics.json").is_file()
    assert (tmp_path / "table.csv").is_file()
    for cell in payload["cells"]:
        assert (tmp_path / "run" / f"scores_{cell}.csv").is_file()

    # Mask bank contains one PNG per (probe, cell) pair: 2 probes x 4 cells.
    masks = list((tmp_path / "masks").rglob("*.png"))
    assert len(masks) == 8

    # The verifier sees pooled color: masking pixels lowers the genuine score.
    genuine_masked = payload["cells"]["rect_50"]
    assert genuine_masked["eer"] == pytest.approx(0.0)


def test_run_e1_reuses_saved_masks(tmp_path: Path) -> None:
    _write_manifests(tmp_path)
    config = _config(tmp_path)
    run_e1(config, verifier=_ColorVerifier())

    masks_before = {path.name: path.read_bytes() for path in (tmp_path / "masks").rglob("*.png")}
    run_e1(config, verifier=_ColorVerifier())
    masks_after = {path.name: path.read_bytes() for path in (tmp_path / "masks").rglob("*.png")}

    assert masks_before == masks_after
