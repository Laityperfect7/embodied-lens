"""Source interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from embodied_lens.frame import Frame


class CameraSource(ABC):
    """Minimal interface implemented by every visual source."""

    def __init__(self, source_id: str) -> None:
        if not source_id.strip():
            raise ValueError("source_id cannot be empty.")
        self.source_id = source_id
        self._is_open = False

    @property
    def is_open(self) -> bool:
        return self._is_open

    def open(self) -> None:
        self._is_open = True

    @abstractmethod
    def read(self, timeout_s: float | None = None) -> Frame:
        """Return the next frame or raise SourceError."""

    def close(self) -> None:
        self._is_open = False

    def __enter__(self) -> CameraSource:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def frames(self, limit: int | None = None) -> Iterator[Frame]:
        count = 0
        while limit is None or count < limit:
            yield self.read()
            count += 1

    def _require_open(self) -> None:
        if not self._is_open:
            raise RuntimeError(f"Source {self.source_id!r} is not open.")
