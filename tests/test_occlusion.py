import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
from PIL import Image

from eartrust.data.occlusion import (
    OCCLUSION_TYPES,
    SEVERITY_LEVELS,
    MaskSpec,
    compose,
    full_grid,
    occlusion_mask,
    stable_hash,
)


def _image_path() -> str:
    return "raw/vggface_ear/VGGFace-Ear Dataset Annotations/CroppedEars/train600a/n000001/000_01_0.jpg"


def test_mask_is_deterministic_per_image_type_severity() -> None:
    path = _image_path()
    for occlusion_type in OCCLUSION_TYPES:
        for severity in SEVERITY_LEVELS:
            first = occlusion_mask(path, occlusion_type, severity, 112, 112)
            second = occlusion_mask(path, occlusion_type, severity, 112, 112)
            assert first.shape == (112, 112)
            assert first.dtype == np.float32
            assert np.array_equal(first, second)


def test_mask_differs_across_images_and_cells() -> None:
    severity = 0.30
    masks = [
        occlusion_mask(f"path_{index}.jpg", "rect", severity, 112, 112)
        for index in range(8)
    ]
    assert any(
        not np.array_equal(masks[0], other) for other in masks[1:]
    ), "different images must not share identical masks"

    cells = [occlusion_mask(_image_path(), "blob", s, 112, 112) for s in SEVERITY_LEVELS]
    assert cells[0].sum() < cells[1].sum() < cells[2].sum()


def test_mask_area_close_to_severity() -> None:
    path = _image_path()
    for occlusion_type in OCCLUSION_TYPES:
        for severity in SEVERITY_LEVELS:
            mask = occlusion_mask(path, occlusion_type, severity, 112, 112)
            actual = float(mask.mean())
            assert abs(actual - severity) <= 0.05, (occlusion_type, severity, actual)


def test_compose_blacks_out_masked_pixels() -> None:
    image = np.full((8, 8, 3), 200, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.float32)
    mask[2:4, 3:5] = 1.0

    composed = compose(image, mask, fill_value=0.0)

    assert composed.shape == image.shape
    assert composed[2:4, 3:5].max() == 0
    assert composed[0, 0].min() == 200
    assert composed[0, 0].max() == 200


def test_mask_bank_round_trip(tmp_path) -> None:
    spec = MaskSpec(occlusion_type="rect", severity=0.3)
    path = tmp_path / "mask.png"
    mask = occlusion_mask(_image_path(), spec.occlusion_type, spec.severity, 32, 32)
    Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(path, format="PNG")
    with Image.open(path) as handle:
        loaded = np.asarray(handle.convert("L"), dtype=np.float32) / 255.0
    assert np.allclose(mask, loaded, atol=1 / 255)


def test_full_grid_has_twelve_cells() -> None:
    specs = full_grid()
    assert len(specs) == 12
    assert len({spec.label for spec in specs}) == 12


def test_stable_hash_is_order_independent_and_int() -> None:
    a = stable_hash("a.jpg", "rect", 0.3)
    b = stable_hash("a.jpg", "rect", 0.3)
    c = stable_hash("b.jpg", "rect", 0.3)
    assert isinstance(a, int)
    assert a == b
    assert a != c
