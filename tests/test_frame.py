import time

import numpy as np
import pytest

from embodied_lens import Frame, FrameBundle


def make_frame(source: str = "front", sequence: int = 0, timestamp: int = 10) -> Frame:
    return Frame(np.zeros((8, 12, 3), dtype=np.uint8), source, sequence, timestamp)


def test_frame_properties_and_age() -> None:
    frame = make_frame(timestamp=1_000_000)
    assert (frame.height, frame.width, frame.channels) == (8, 12, 3)
    assert frame.age_ms(3_500_000) == 2.5
    assert frame.age_ms(0) == 0.0
    assert frame.pixels.flags.c_contiguous


@pytest.mark.parametrize(
    ("pixels", "message"),
    [
        (np.zeros((2, 2), dtype=np.float32), "uint8"),
        (np.zeros((2,), dtype=np.uint8), "HW or HWC"),
        (np.zeros((2, 2, 2), dtype=np.uint8), "1, 3, or 4"),
    ],
)
def test_frame_rejects_invalid_pixels(pixels: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Frame(pixels, "front", 0)


def test_frame_rejects_invalid_identity() -> None:
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="source_id"):
        Frame(pixels, " ", 0)
    with pytest.raises(ValueError, match="sequence"):
        Frame(pixels, "front", -1)
    with pytest.raises(ValueError, match="captured_at_ns"):
        Frame(pixels, "front", 0, -1)


def test_as_rgb_handles_gray_single_channel_and_alpha() -> None:
    gray = Frame(np.ones((2, 3), dtype=np.uint8), "gray", 0)
    single = Frame(np.ones((2, 3, 1), dtype=np.uint8), "single", 0)
    rgba = Frame(np.ones((2, 3, 4), dtype=np.uint8), "rgba", 0)
    assert gray.as_rgb().shape == (2, 3, 3)
    assert single.as_rgb().shape == (2, 3, 3)
    assert rgba.as_rgb().shape == (2, 3, 3)


def test_fingerprint_and_derived_frame_metadata() -> None:
    first = make_frame()
    second = first.with_pixels(np.full((4, 4, 3), 9, dtype=np.uint8), transformed=True)
    assert first.fingerprint() != second.fingerprint()
    assert second.source_id == first.source_id
    assert second.metadata["transformed"] is True
    with pytest.raises(TypeError):
        second.metadata["bad"] = True  # type: ignore[index]


def test_bundle_skew_selection_and_metadata() -> None:
    front = make_frame("front", timestamp=1_000_000)
    wrist = make_frame("wrist", timestamp=3_500_000)
    bundle = FrameBundle({"front": front, "wrist": wrist}, task="move", metadata={"run": 1})
    assert bundle.skew_ms == 2.5
    assert bundle.latest_capture_ns == 3_500_000
    selected = bundle.select("wrist")
    assert tuple(selected.frames) == ("wrist",)
    assert selected.task == "move"
    with pytest.raises(KeyError, match="Unknown"):
        bundle.select("missing")


def test_bundle_rejects_invalid_content() -> None:
    with pytest.raises(ValueError, match="at least one"):
        FrameBundle({})
    with pytest.raises(ValueError, match="cannot be empty"):
        FrameBundle({" ": make_frame()})
    with pytest.raises(TypeError, match="not a Frame"):
        FrameBundle({"front": object()})  # type: ignore[dict-item]


def test_default_timestamp_uses_monotonic_clock() -> None:
    before = time.monotonic_ns()
    frame = Frame(np.zeros((2, 2, 3), dtype=np.uint8), "front", 0)
    after = time.monotonic_ns()
    assert before <= frame.captured_at_ns <= after
