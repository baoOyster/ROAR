"""End-to-end test of the clean-probe ROAR control runner (scripts/eval_roar_clean.py)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
from PIL import Image

from eartrust.data.manifest import load_pair_manifest, load_split_manifest
from eartrust.eval.run_roar import ROAREvalConfig
from eartrust.models.edgeface import EdgeFaceVerifier
from eartrust.models.roar import ROARPipeline

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import eval_roar_clean


def _write_csv(path: Path, header: tuple[str, ...], rows: list[tuple[object, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="JPEG")


class _WideVerifier(torch.nn.Module):
    """512-dim embedding so the reliability head matches the real shape."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pooled = images.mean(dim=(2, 3)).repeat(1, 512 // 3 + 1)[:, :512]
        return torch.nn.functional.normalize(pooled, dim=1)


def test_eval_roar_clean_reports_all_five_modes(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "split.csv",
        ("image", "identity", "split"),
        [
            ("train/a.jpg", "idR", "train"),
            ("val/a.jpg", "idV", "val"),
            ("test/t1_a.jpg", "idT1", "test"),
            ("test/t1_b.jpg", "idT1", "test"),
            ("test/t2_a.jpg", "idT2", "test"),
            ("test/t2_b.jpg", "idT2", "test"),
        ],
    )
    for name, color in {
        "train/a.jpg": (10, 10, 10),
        "val/a.jpg": (120, 120, 120),
        "test/t1_a.jpg": (20, 20, 200),
        "test/t1_b.jpg": (20, 20, 200),
        "test/t2_a.jpg": (200, 200, 20),
        "test/t2_b.jpg": (200, 200, 20),
    }.items():
        _image(tmp_path / name, color)
    pairs = [
        ("t-g1", "test/t1_a.jpg", "idT1", "test/t1_b.jpg", "idT1", 1),
        ("t-g2", "test/t2_a.jpg", "idT2", "test/t2_b.jpg", "idT2", 1),
        ("t-i1", "test/t1_a.jpg", "idT1", "test/t2_a.jpg", "idT2", 0),
        ("t-i2", "test/t1_b.jpg", "idT1", "test/t2_b.jpg", "idT2", 0),
    ]
    _write_csv(
        tmp_path / "pairs.csv",
        ("pair_id", "path_a", "identity_a", "path_b", "identity_b", "label"),
        pairs,
    )

    backbone = _WideVerifier()
    verifier = EdgeFaceVerifier(backbone, input_size=16)
    pipeline = ROARPipeline(backbone, embedding_dim=512, input_size=16)
    checkpoint = tmp_path / "roar.pt"
    torch.save({"pipeline": pipeline.state_dict()}, checkpoint)

    config = ROAREvalConfig(
        experiment="roar_clean_test",
        split_manifest=tmp_path / "split.csv",
        val_pairs=tmp_path / "pairs.csv",
        test_pairs=tmp_path / "pairs.csv",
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
        roar_checkpoint=checkpoint,
        roar_repo=None,
        roar_file="roar.pt",
        roar_revision=None,
        verifier_repo=None,
        verifier_file=None,
        verifier_revision=None,
    )
    split = load_split_manifest(config.split_manifest)
    test_manifest = load_pair_manifest(
        config.test_pairs, split, "test", data_root=tmp_path, check_files=True
    )
    rows, payload = eval_roar_clean.evaluate_config(
        config,
        {},
        tmp_path,
        torch.device("cpu"),
        split,
        test_manifest,
        config.far_targets,
        config.bootstrap_samples,
        config.seed,
        verifier=verifier,
    )

    assert {row["mode"] for row in rows} == {
        "original",
        "restored_predmask",
        "restored_zeromask",
        "fused_predmask",
        "gated_predmask",
    }
    assert len(rows) == 5
    # Gate metadata is recorded on every row.
    assert all("gate_coverage_tau" in row for row in rows)
    assert payload["gate"]["coverage_tau"] == 0.01
    for row in rows:
        assert 0.0 <= float(row["eer"]) <= 1.0
        assert "eer_ci_low" in row and "eer_ci_high" in row
    assert payload["modes"]["restored_predmask"]["pred_mask_coverage"] is not None
    assert payload["modes"]["restored_predmask"]["pred_severity"] is not None
    # The clean sanity branch must be threshold-free and match on both modes.
    assert payload["counts"]["test_pairs"] == 4
