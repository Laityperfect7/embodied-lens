"""Optional OpenCV camera and video source."""

from __future__ import annotations

from typing import Any

import numpy as np

from embodied_lens.errors import SourceError, SourceExhausted
from embodied_lens.frame import Frame
from embodied_lens.sources.base import CameraSource


class OpenCVCamera(CameraSource):
    """Read a webcam, RTSP endpoint, or video through an optional OpenCV backend."""

    def __init__(
        self,
        device: int | str = 0,
        source_id: str = "front",
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        loop: bool = False,
    ) -> None:
        super().__init__(source_id)
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.loop = loop
        self._capture: Any = None
        self._sequence = 0

    @staticmethod
    def _cv2() -> Any:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SourceError(
                "OpenCV support is optional. Install EmbodiedLens with the 'opencv' extra."
            ) from exc
        return cv2

    def open(self) -> None:
        cv2 = self._cv2()
        capture = cv2.VideoCapture(self.device)
        if not capture.isOpened():
            capture.release()
            raise SourceError(f"Could not open OpenCV source: {self.device!r}")
        if self.width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps is not None:
            capture.set(cv2.CAP_PROP_FPS, self.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._capture = capture
        self._sequence = 0
        super().open()

    def read(self, timeout_s: float | None = None) -> Frame:
        del timeout_s
        self._require_open()
        cv2 = self._cv2()
        capture = self._capture
        ok, bgr = capture.read()
        if not ok and self.loop and isinstance(self.device, str):
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = capture.read()
        if not ok:
            if isinstance(self.device, str):
                raise SourceExhausted(f"Video source {self.device!r} is exhausted.")
            raise SourceError(f"Could not read from camera {self.device!r}.")
        pixels = np.ascontiguousarray(bgr[:, :, ::-1])
        frame = Frame(
            pixels=pixels,
            source_id=self.source_id,
            sequence=self._sequence,
            metadata={"kind": "opencv", "device": str(self.device)},
        )
        self._sequence += 1
        return frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        super().close()
