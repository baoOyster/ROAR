import numpy as np
import pytest

pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from eartrust.eval.run_inpaint import (
    InpaintConfig,
    inpaint_image,
    run_inpaint,
)


class _DummyVerifier(nn.Module):
    def forward(self, images):
        pooled = images.mean(dim=(2, 3))
        features = torch.cat((pooled, torch.ones_like(pooled[:, :1])), dim=1)
        return F.normalize(features, dim=1)


def test_inpaint_image_fills_occluded_pixels() -> None:
    image = np.full((16, 16, 3), 200, dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.float32)
    mask[4:12, 4:12] = 1.0

    restored = inpaint_image(image, mask, "telea", radius=3)

    assert restored.shape == image.shape
    assert restored.dtype == np.uint8
    # visible pixels unchanged
    assert (restored[0, 0] == 200).all()
    # occluded hole was filled by neighbouring color
    assert (restored[8, 8] == 200).all()


def test_inpaint_image_without_mask_is_identity() -> None:
    image = np.full((8, 8, 3), 100, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.float32)

    restored = inpaint_image(image, mask, "telea", radius=3)

    assert (restored == image).all()


def test_inpaint_config_rejects_unknown_method(tmp_path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "experiment: bad\n"
        "split_manifest: s.csv\n"
        "val_pairs: v.csv\n"
        "test_pairs: t.csv\n"
        "model:\n"
        "  variant: dummy\n"
        "metrics:\n"
        "  far_targets: [0.5]\n"
        "output:\n"
        "  run_dir: r\n"
        "  table: t.csv\n"
        "inpaint:\n"
        "  method: bogus\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown inpaint method"):
        InpaintConfig.from_yaml(path)


def test_run_inpaint_end_to_end(tmp_path) -> None:
    import csv

    def _write_csv(path, header, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)

    split_rows = [
        ("train/a.jpg", "idR", "train"),
        ("train/b.jpg", "idR", "train"),
        ("val/a.jpg", "idV1", "val"),
        ("val/b.jpg", "idV1", "val"),
        ("val/c.jpg", "idV2", "val"),
        ("test/a.jpg", "idT1", "test"),
        ("test/b.jpg", "idT1", "test"),
        ("test/c.jpg", "idT2", "test"),
        ("test/d.jpg", "idT2", "test"),
    ]
    _write_csv(tmp_path / "split.csv", ("image", "identity", "split"), split_rows)
    _write_csv(
        tmp_path / "test_pairs.csv",
        ("pair_id", "path_a", "identity_a", "path_b", "identity_b", "label"),
        [
            ("t-g", "test/a.jpg", "idT1", "test/b.jpg", "idT1", 1),
            ("t-i", "test/a.jpg", "idT1", "test/c.jpg", "idT2", 0),
        ],
    )

    from PIL import Image

    for name, color in {
        "test/a.jpg": (20, 20, 200),
        "test/b.jpg": (20, 20, 200),
        "test/c.jpg": (200, 200, 20),
        "test/d.jpg": (200, 200, 20),
    }.items():
        image_path = tmp_path / name
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (24, 24), color).save(image_path, format="JPEG")

    config = InpaintConfig(
        experiment="inpaint_test",
        split_manifest=tmp_path / "split.csv",
        val_pairs=tmp_path / "val_pairs.csv",
        test_pairs=tmp_path / "test_pairs.csv",
        data_root=tmp_path,
        model_variant="dummy",
        input_size=16,
        batch_size=2,
        device="cpu",
        far_targets=(0.5,),
        bootstrap_samples=0,
        seed=1,
        run_dir=tmp_path / "run",
        table_path=tmp_path / "table.csv",
        mask_bank=None,
        checkpoint=None,
        checkpoint_repo=None,
        checkpoint_file=None,
        checkpoint_revision=None,
        types=("rect",),
        severities=(0.3,),
        save_masks=False,
        method="telea",
        radius=2,
    )

    payload = run_inpaint(config, verifier=_DummyVerifier())

    assert payload["counts"]["cells"] == 1
    assert "rect_30" in payload["cells"]
    assert payload["inpaint"] == {"method": "telea", "radius": 2}
    assert np.isfinite(payload["cells"]["rect_30"]["eer"])
