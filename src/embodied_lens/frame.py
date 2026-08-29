"""Small, explicit data contracts for visual observations."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from hashlib import blake2s
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

RGBArray = NDArray[np.uint8]


def _frozen_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True)
class Frame:
    """One timestamped image in HWC layout.

    Pixel buffers are treated as immutable by EmbodiedLens. Callers that keep a
    mutable reference to the input array should not modify it after construction.
    """

    pixels: RGBArray
    source_id: str
    sequence: int
    captured_at_ns: int = field(default_factory=time.monotonic_ns)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pixels = np.asarray(self.pixels)
        if pixels.dtype != np.uint8:
            raise ValueError(f"Frame pixels must use uint8, received {pixels.dtype}.")
        if pixels.ndim not in (2, 3):
            raise ValueError(f"Frame pixels must be HW or HWC, received shape {pixels.shape}.")
        if pixels.ndim == 3 and pixels.shape[2] not in (1, 3, 4):
            raise ValueError("HWC frames must have 1, 3, or 4 channels.")
        if not self.source_id.strip():
            raise ValueError("source_id cannot be empty.")
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative.")
        if self.captured_at_ns < 0:
            raise ValueError("captured_at_ns must be non-negative.")
        object.__setattr__(self, "pixels", np.ascontiguousarray(pixels))
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])

    @property
    def channels(self) -> int:
        return 1 if self.pixels.ndim == 2 else int(self.pixels.shape[2])

    def age_ms(self, now_ns: int | None = None) -> float:
        """Return the monotonic age of the frame in milliseconds."""
        current = time.monotonic_ns() if now_ns is None else now_ns
        return max(0.0, (current - self.captured_at_ns) / 1_000_000.0)

    def as_rgb(self) -> RGBArray:
        """Return a contiguous three-channel RGB view or copy."""
        if self.pixels.ndim == 2:
            return np.repeat(self.pixels[:, :, None], 3, axis=2)
        if self.pixels.shape[2] == 1:
            return np.repeat(self.pixels, 3, axis=2)
        if self.pixels.shape[2] == 4:
            return np.ascontiguousarray(self.pixels[:, :, :3])
        return self.pixels

    def fingerprint(self, digest_size: int = 8) -> str:
        """Create a fast content fingerprint used by the frozen-frame monitor."""
        sample = self.as_rgb()[::8, ::8]
        return blake2s(sample.tobytes(), digest_size=digest_size).hexdigest()

    def with_pixels(self, pixels: RGBArray, **metadata: Any) -> Frame:
        """Create a derived frame while preserving capture identity."""
        merged = dict(self.metadata)
        merged.update(metadata)
        return replace(self, pixels=pixels, metadata=merged)


@dataclass(frozen=True)
class FrameBundle:
    """A synchronized, named collection of frames."""

    frames: Mapping[str, Frame]
    task: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        copied = dict(self.frames)
        if not copied:
            raise ValueError("A FrameBundle requires at least one frame.")
        for name, frame in copied.items():
            if not name.strip():
                raise ValueError("Frame names cannot be empty.")
            if not isinstance(frame, Frame):
                raise TypeError(f"Bundle item {name!r} is not a Frame.")
        object.__setattr__(self, "frames", MappingProxyType(copied))
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))

    @property
    def skew_ms(self) -> float:
        timestamps = [frame.captured_at_ns for frame in self.frames.values()]
        return (max(timestamps) - min(timestamps)) / 1_000_000.0

    @property
    def latest_capture_ns(self) -> int:
        return max(frame.captured_at_ns for frame in self.frames.values())

    def select(self, *names: str) -> FrameBundle:
        missing = set(names).difference(self.frames)
        if missing:
            raise KeyError(f"Unknown frame names: {sorted(missing)}")
        return FrameBundle(
            frames={name: self.frames[name] for name in names},
            task=self.task,
            metadata=self.metadata,
        )
