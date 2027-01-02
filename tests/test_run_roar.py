import csv
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
from PIL import Image

from eartrust.eval.run_roar import ROAREvalConfig, run_roar_eval


def _write_csv(path: Path, header: tuple[str, ...], rows: list[tuple[object, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="JPEG")


def test_roar_eval_runs_end_to_end(tmp_path: Path) -> None:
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
    val_pairs = [
        ("v-g", "val/a.jpg", "idV1", "val/b.jpg", "idV1", 1),
        ("v-i", "val/a.jpg", "idV1", "val/c.jpg", "idV2", 0),
    ]
    test_pairs = [
        ("t-g", "test/a.jpg", "idT1", "test/b.jpg", "idT1", 1),
        ("t-i", "test/a.jpg", "idT1", "test/c.jpg", "idT2", 0),
    ]
    _write_csv(
        tmp_path / "val_pairs.csv",
        ("pair_id", "path_a", "identity_a", "path_b", "identity_b", "label"),
        val_pairs,
    )
    _write_csv(
        tmp_path / "test_pairs.csv",
        ("pair_id", "path_a", "identity_a", "path_b", "identity_b", "label"),
        test_pairs,
    )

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

    # Tiny ROAR pipeline checkpoint saved in the trainer format.
    from eartrust.models.arcface import FinetuneModel  # noqa: F401
    from eartrust.models.roar import ROARPipeline

    class _DummyVerifier(torch.nn.Module):
        def forward(self, images):
            pooled = images.mean(dim=(2, 3))
            features = torch.cat((pooled, torch.ones_like(pooled[:, :1])), dim=1)
            return torch.nn.functional.normalize(features, dim=1)

    from eartrust.models.edgeface import EdgeFaceVerifier

    class _WideVerifier(torch.nn.Module):
        """512-dim embedding so the reliability head matches the real shape."""

        def forward(self, images):
            pooled = images.mean(dim=(2, 3)).repeat(1, 512 // 3 + 1)[:, :512]
            return torch.nn.functional.normalize(pooled, dim=1)

    backbone = _WideVerifier()
    verifier = EdgeFaceVerifier(backbone, input_size=16)
    pipeline = ROARPipeline(backbone, embedding_dim=512, input_size=16)
    checkpoint_path = tmp_path / "roar.pt"
    torch.save({"pipeline": pipeline.state_dict()}, checkpoint_path)

    config = ROAREvalConfig(
        experiment="roar_test",
        split_manifest=tmp_path / "split.csv",
        val_pairs=tmp_path / "val_pairs.csv",
        test_pairs=tmp_path / "test_pairs.csv",
        data_root=tmp_path,
        model_variant="dummy",
        embedding_dim=512,
        input_size=16,
        batch_size=2,
        device="cpu",
        far_targets=(0.5,),
        bootstrap_samples=5,
        seed=1,
        run_dir=tmp_path / "run",
        table_path=tmp_path / "table.csv",
        mask_bank=None,
        prefill="black",
        types=("rect",),
        severities=(0.3,),
        roar_checkpoint=checkpoint_path,
        roar_repo=None,
        roar_file=None,
        roar_revision=None,
        verifier_repo=None,
        verifier_file=None,
        verifier_revision=None,
    )

    payload = run_roar_eval(config, verifier=verifier)

    assert set(payload["cells"]["rect_30"]) == {
        "original",
        "restored",
        "fused",
        "gated",
    }
    assert (tmp_path / "run" / "metrics.json").is_file()
    assert (tmp_path / "table.csv").is_file()
    assert (tmp_path / "run" / "scores_rect_30_restored.csv").is_file()
