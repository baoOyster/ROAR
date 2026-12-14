import numpy as np
import pytest
from PIL import Image

from eartrust.data import load_rgb, pad_to_square, preprocess_image, preprocess_pil


def test_pad_replicates_the_bottom_edge() -> None:
    image = Image.new("RGB", (2, 1))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((1, 0), (0, 0, 255))
    padded = np.asarray(pad_to_square(image))
    assert padded.shape == (2, 2, 3)
    assert tuple(padded[1, 0]) == (255, 0, 0)
    assert tuple(padded[1, 1]) == (0, 0, 255)


def test_pad_replicates_the_right_edge() -> None:
    image = Image.new("RGB", (1, 2))
    image.putpixel((0, 0), (0, 255, 0))
    image.putpixel((0, 1), (0, 0, 255))
    padded = np.asarray(pad_to_square(image))
    assert padded.shape == (2, 2, 3)
    assert tuple(padded[0, 1]) == (0, 255, 0)
    assert tuple(padded[1, 1]) == (0, 0, 255)


def test_square_image_is_not_resized_by_padding() -> None:
    image = Image.new("RGB", (5, 5), (10, 20, 30))
    padded = pad_to_square(image)
    assert padded.size == (5, 5)
    assert padded is not image


def test_preprocess_shape_dtype_and_rgb(tmp_path) -> None:
    path = tmp_path / "gray.jpg"
    Image.new("L", (10, 20), 127).save(path)
    array = preprocess_image(path)
    assert array.shape == (112, 112, 3)
    assert array.dtype == np.uint8
    assert array[..., 0].min() == 127


def test_preprocess_honours_exif_orientation(tmp_path) -> None:
    path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (10, 20), (1, 2, 3))
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees clockwise on display
    image.save(path, exif=exif)

    loaded = load_rgb(path)
    assert loaded.size == (20, 10)
    assert preprocess_image(path).shape == (112, 112, 3)


def test_preprocess_is_deterministic(tmp_path) -> None:
    path = tmp_path / "image.jpg"
    Image.new("RGB", (13, 41), (5, 6, 7)).save(path)
    first = preprocess_image(path)
    second = preprocess_image(path)
    assert np.array_equal(first, second)


def test_invalid_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="size must be positive"):
        preprocess_pil(Image.new("RGB", (4, 4)), size=0)
