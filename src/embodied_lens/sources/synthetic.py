"""Deterministic source used for demos, tests, and integration bring-up."""

from __future__ import annotations

import time

import numpy as np

from embodied_lens.frame import Frame
from embodied_lens.sources.base import CameraSource


class SyntheticCamera(CameraSource):
    """Generate a moving RGB calibration pattern without camera hardware."""

    def __init__(
        self,
        source_id: str = "front",
        size: tuple[int, int] = (240, 320),
        fps: float = 30.0,
        realtime: bool = False,
    ) -> None:
        super().__init__(source_id)
        height, width = size
        if height <= 0 or width <= 0:
            raise ValueError("Synthetic camera dimensions must be positive.")
        if fps <= 0:
            raise ValueError("fps must be positive.")
        self.size = (height, width)
        self.fps = fps
        self.realtime = realtime
        self._sequence = 0
        self._next_frame_at = 0.0

    def open(self) -> None:
        super().open()
        self._sequence = 0
        self._next_frame_at = time.monotonic()

    def read(self, timeout_s: float | None = None) -> Frame:
        del timeout_s
        self._require_open()
        if self.realtime:
            delay = self._next_frame_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next_frame_at = max(self._next_frame_at, time.monotonic()) + 1.0 / self.fps

        height, width = self.size
        yy, xx = np.indices((height, width), dtype=np.uint16)
        phase = self._sequence * 7
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        pixels[:, :, 0] = (xx + phase) % 256
        pixels[:, :, 1] = (yy * 2 + phase) % 256
        pixels[:, :, 2] = ((xx // 2 + yy // 2) + phase * 2) % 256

        frame = Frame(
            pixels=pixels,
            source_id=self.source_id,
            sequence=self._sequence,
            metadata={"kind": "synthetic", "fps": self.fps},
        )
        self._sequence += 1
        return frame
