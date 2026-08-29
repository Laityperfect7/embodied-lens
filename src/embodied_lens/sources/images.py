"""Image-folder source."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

from embodied_lens.errors import SourceError, SourceExhausted
from embodied_lens.frame import Frame
from embodied_lens.sources.base import CameraSource

PathLike = str | Path
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class ImageFolderSource(CameraSource):
    """Read a deterministic sequence of RGB images from a directory."""

    def __init__(self, directory: PathLike, source_id: str = "front", loop: bool = False) -> None:
        super().__init__(source_id)
        self.directory = Path(directory)
        self.loop = loop
        self._paths: list[Path] = []
        self._index = 0
        self._sequence = 0

    def open(self) -> None:
        if not self.directory.is_dir():
            raise SourceError(f"Image directory does not exist: {self.directory}")
        self._paths = sorted(
            path
            for path in self.directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )
        if not self._paths:
            raise SourceError(f"No supported images found in: {self.directory}")
        self._index = 0
        self._sequence = 0
        super().open()

    def read(self, timeout_s: float | None = None) -> Frame:
        del timeout_s
        self._require_open()
        if self._index >= len(self._paths):
            if not self.loop:
                raise SourceExhausted(f"Image source {self.source_id!r} is exhausted.")
            self._index = 0

        path = self._paths[self._index]
        try:
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
        except (OSError, ValueError) as exc:
            raise SourceError(f"Could not decode image: {path}") from exc

        frame = Frame(
            pixels=pixels,
            source_id=self.source_id,
            sequence=self._sequence,
            metadata={"kind": "image", "path": str(path)},
        )
        self._index += 1
        self._sequence += 1
        return frame

    @property
    def paths(self) -> Iterable[Path]:
        return tuple(self._paths)
