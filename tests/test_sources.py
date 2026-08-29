from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from embodied_lens.errors import SourceError, SourceExhausted
from embodied_lens.sources import ImageFolderSource, OpenCVCamera, SyntheticCamera


def test_synthetic_camera_lifecycle_and_motion() -> None:
    camera = SyntheticCamera("front", size=(8, 12), fps=20)
    with pytest.raises(RuntimeError, match="not open"):
        camera.read()
    with camera:
        first = camera.read()
        second = camera.read()
    assert first.pixels.shape == (8, 12, 3)
    assert first.sequence == 0 and second.sequence == 1
    assert not np.array_equal(first.pixels, second.pixels)
    assert not camera.is_open


def test_synthetic_camera_validation() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        SyntheticCamera(size=(0, 1))
    with pytest.raises(ValueError, match="fps"):
        SyntheticCamera(fps=0)


def write_image(path: Path, value: int) -> None:
    Image.fromarray(np.full((4, 5, 3), value, np.uint8)).save(path)


def test_image_folder_order_exhaustion_and_loop(tmp_path: Path) -> None:
    write_image(tmp_path / "b.png", 2)
    write_image(tmp_path / "a.png", 1)
    (tmp_path / "ignored.txt").write_text("no", encoding="utf-8")
    source = ImageFolderSource(tmp_path)
    with source:
        assert Path(source.read().metadata["path"]).name == "a.png"
        assert Path(source.read().metadata["path"]).name == "b.png"
        with pytest.raises(SourceExhausted):
            source.read()
        assert len(tuple(source.paths)) == 2
    loop = ImageFolderSource(tmp_path, loop=True)
    with loop:
        assert [loop.read().sequence for _ in range(3)] == [0, 1, 2]


def test_image_folder_open_errors(tmp_path: Path) -> None:
    with pytest.raises(SourceError, match="does not exist"):
        ImageFolderSource(tmp_path / "missing").open()
    with pytest.raises(SourceError, match="No supported"):
        ImageFolderSource(tmp_path).open()
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    source = ImageFolderSource(tmp_path)
    source.open()
    with pytest.raises(SourceError, match="decode"):
        source.read()
    source.close()


class FakeCapture:
    def __init__(self, opened: bool = True, ok: bool = True) -> None:
        self.opened = opened
        self.ok = ok
        self.released = False
        self.set_calls = []

    def isOpened(self) -> bool:
        return self.opened

    def release(self) -> None:
        self.released = True

    def set(self, *args: object) -> None:
        self.set_calls.append(args)

    def read(self) -> tuple[bool, np.ndarray]:
        pixels = np.zeros((2, 3, 3), dtype=np.uint8)
        pixels[:, :, 0] = 10
        return self.ok, pixels


class FakeCV2:
    CAP_PROP_FRAME_WIDTH = 1
    CAP_PROP_FRAME_HEIGHT = 2
    CAP_PROP_FPS = 3
    CAP_PROP_BUFFERSIZE = 4
    CAP_PROP_POS_FRAMES = 5

    def __init__(self, capture: FakeCapture) -> None:
        self.capture = capture

    def VideoCapture(self, _: object) -> FakeCapture:
        return self.capture


def test_opencv_source_with_fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture()
    backend = FakeCV2(capture)
    monkeypatch.setattr(OpenCVCamera, "_cv2", staticmethod(lambda: backend))
    source = OpenCVCamera(0, width=640, height=480, fps=30)
    with source:
        frame = source.read()
    assert frame.pixels[0, 0].tolist() == [0, 0, 10]
    assert len(capture.set_calls) == 4
    assert capture.released


def test_opencv_open_and_read_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = FakeCapture(opened=False)
    monkeypatch.setattr(OpenCVCamera, "_cv2", staticmethod(lambda: FakeCV2(closed)))
    with pytest.raises(SourceError, match="Could not open"):
        OpenCVCamera(0).open()
    exhausted = FakeCapture(ok=False)
    monkeypatch.setattr(OpenCVCamera, "_cv2", staticmethod(lambda: FakeCV2(exhausted)))
    video = OpenCVCamera("video.mp4")
    video.open()
    with pytest.raises(SourceExhausted):
        video.read()
    video.close()
