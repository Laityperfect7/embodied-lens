import numpy as np
import pytest

from embodied_lens import CenterCrop, Compose, ConvertRGB, Frame, Letterbox, Resize


def frame(pixels: np.ndarray) -> Frame:
    return Frame(pixels.astype(np.uint8), "front", 0)


def test_resize_and_compose_preserve_identity() -> None:
    source = frame(np.zeros((20, 40, 3)))
    result = Compose([ConvertRGB(), Resize((10, 12))])(source)
    assert result.pixels.shape == (10, 12, 3)
    assert result.source_id == "front"
    assert result.metadata["color_space"] == "RGB"
    assert result.metadata["resize"]["mode"] == "stretch"


def test_center_crop_uses_center_without_upscale() -> None:
    pixels = np.zeros((10, 12, 3), dtype=np.uint8)
    pixels[3:7, 4:8] = 255
    result = CenterCrop((4, 4))(frame(pixels))
    assert result.pixels.shape == (4, 4, 3)
    assert np.all(result.pixels == 255)


def test_center_crop_upscales_small_input() -> None:
    result = CenterCrop((8, 8))(frame(np.full((2, 4, 3), 100)))
    assert result.pixels.shape == (8, 8, 3)


def test_letterbox_preserves_aspect_ratio_and_color() -> None:
    source = frame(np.full((10, 20, 3), 255))
    result = Letterbox((20, 20), color=(1, 2, 3))(source)
    assert result.pixels.shape == (20, 20, 3)
    assert np.array_equal(result.pixels[0, 0], [1, 2, 3])
    assert np.array_equal(result.pixels[10, 10], [255, 255, 255])
    assert result.metadata["resize"]["offset"] == (5, 0)


def test_convert_rgb_expands_grayscale() -> None:
    result = ConvertRGB()(frame(np.ones((3, 4))))
    assert result.pixels.shape == (3, 4, 3)


def test_invalid_sizes_are_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="positive"):
        Resize((0, 1))
    with pytest.raises(ValueError, match="positive"):
        CenterCrop((1, 0))
    with pytest.raises(ValueError, match="positive"):
        Letterbox((-1, 2))
