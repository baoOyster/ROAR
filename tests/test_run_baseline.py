import csv
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
from PIL import Image
from torch import nn
from torch.nn import functional as F

from eartrust.eval.run_baseline import BaselineEvalConfig, run_baseline_eval


def _write_csv(path: Path, header: tuple[str, ...], rows: list[tuple[object, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="JPEG")


class _ColorModel(nn.Module):
    def embed(self, images):
        pooled = images.mean(dim=(2, 3))
        features = torch.cat((pooled, torch.ones_like(pooled[:, :1])), dim=1)
        return F.normalize(features, dim=1)


def test_run_baseline_eval_writes_metrics(tmp_path: Path) -> None:
    split_rows = [
        ("train/a.jpg", "idR", "train"),
        ("train/b.jpg", "idR", "train"),
        ("val/a.jpg", "idV1", "val"),
        ("val/b.jpg", "idV1", "val"),
        ("val/c.jpg", "idV2", "val"),
        ("val/d.jpg", "idV2", "val"),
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
    _write_csv(tmp_path / "val_pairs.csv", ("pair_id",), [("unused",)])

    colors = {
        "train/a.jpg": (10, 10, 10),
        "train/b.jpg": (10, 10, 10),
        "val/a.jpg": (200, 20, 20),
        "val/b.jpg": (200, 20, 20),
        "val/c.jpg": (20, 200, 20),
        "val/d.jpg": (20, 200, 20),
        "test/a.jpg": (20, 20, 200),
        "test/b.jpg": (20, 20, 200),
        "test/c.jpg": (200, 200, 20),
        "test/d.jpg": (200, 200, 20),
    }
    for name, color in colors.items():
        _image(tmp_path / name, color)

    checkpoint = tmp_path / "ckpt.pt"
    torch.save(_ColorModel().state_dict(), checkpoint)

    from eartrust.train.baseline_vgg16 import VGG16Ear

    reference = VGG16Ear(embedding_dim=4, dropout=0.0, input_size=32)
    torch.save(reference.state_dict(), checkpoint)

    config = BaselineEvalConfig(
        experiment="baseline_test",
        split_manifest=tmp_path / "split.csv",
        val_pairs=tmp_path / "val_pairs.csv",
        test_pairs=tmp_path / "test_pairs.csv",
        data_root=tmp_path,
        backbone="vgg16_bn",
        checkpoint=checkpoint,
        checkpoint_repo=None,
        checkpoint_file=None,
        checkpoint_revision=None,
        embedding_dim=4,
        input_size=32,
        batch_size=2,
        device="cpu",
        types=("rect",),
        severities=(0.5,),
        far_targets=(0.5,),
        bootstrap_samples=10,
        seed=1,
        run_dir=tmp_path / "run",
        table_path=tmp_path / "table.csv",
        mask_bank=None,
    )

    payload = run_baseline_eval(config)

    assert payload["clean"]["eer"] == pytest.approx(0.0)
    assert payload["clean"]["roc_auc"] == pytest.approx(1.0)
    assert "rect_50" in payload["cells"]
    assert (tmp_path / "run" / "metrics.json").is_file()
    assert (tmp_path / "run" / "scores_clean.csv").is_file()
    assert (tmp_path / "table.csv").is_file()
