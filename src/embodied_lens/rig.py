"""Concurrent multi-camera capture."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError

from embodied_lens.errors import SourceError, SynchronizationError
from embodied_lens.frame import FrameBundle
from embodied_lens.sources import CameraSource


class CameraRig:
    """Capture named sources concurrently and enforce a maximum timestamp skew.

    This provides software synchronization. Hardware-triggered cameras should stamp
    frames in their custom ``CameraSource`` implementation for tighter guarantees.
    """

    def __init__(
        self,
        sources: Iterable[CameraSource],
        max_skew_ms: float | None = 50.0,
    ) -> None:
        self.sources = tuple(sources)
        if not self.sources:
            raise ValueError("CameraRig requires at least one source.")
        names = [source.source_id for source in self.sources]
        if len(names) != len(set(names)):
            raise ValueError("CameraRig source IDs must be unique.")
        if max_skew_ms is not None and max_skew_ms < 0:
            raise ValueError("max_skew_ms must be non-negative or None.")
        self.max_skew_ms = max_skew_ms
        self._executor: ThreadPoolExecutor | None = None

    @property
    def is_open(self) -> bool:
        return self._executor is not None

    def open(self) -> None:
        if self.is_open:
            return
        opened: list[CameraSource] = []
        try:
            for source in self.sources:
                source.open()
                opened.append(source)
        except Exception:
            for source in reversed(opened):
                source.close()
            raise
        self._executor = ThreadPoolExecutor(
            max_workers=len(self.sources), thread_name_prefix="embodied-lens-capture"
        )

    def read(self, task: str = "", timeout_s: float | None = None) -> FrameBundle:
        if self._executor is None:
            raise RuntimeError("CameraRig is not open.")
        futures = {
            source.source_id: self._executor.submit(source.read, timeout_s)
            for source in self.sources
        }
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        try:
            frames = {}
            for name, future in futures.items():
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                frames[name] = future.result(timeout=remaining)
        except FuturesTimeoutError as exc:
            for future in futures.values():
                future.cancel()
            raise SourceError("Timed out while waiting for the camera rig.") from exc

        bundle = FrameBundle(frames=frames, task=task)
        if self.max_skew_ms is not None and bundle.skew_ms > self.max_skew_ms:
            raise SynchronizationError(
                f"Camera skew {bundle.skew_ms:.2f} ms exceeds the {self.max_skew_ms:.2f} ms limit."
            )
        return bundle

    def bundles(
        self,
        task: str = "",
        limit: int | None = None,
        timeout_s: float | None = None,
    ) -> Iterator[FrameBundle]:
        count = 0
        while limit is None or count < limit:
            yield self.read(task=task, timeout_s=timeout_s)
            count += 1

    def close(self) -> None:
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        errors = []
        for source in reversed(self.sources):
            try:
                source.close()
            except Exception as exc:  # pragma: no cover - defensive device cleanup
                errors.append(exc)
        if errors:
            raise SourceError(f"Failed to close {len(errors)} camera source(s).") from errors[0]

    def __enter__(self) -> CameraRig:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
