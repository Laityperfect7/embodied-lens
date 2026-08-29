"""Composable, metadata-preserving image transforms."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image

from embodied_lens.frame import Frame

Size = tuple[int, int]


class FrameTransform(Protocol):
    def __call__(self, frame: Frame) -> Frame:
        """Transform one frame."""


def _validate_size(size: Size) -> None:
    if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
        raise ValueError("size must be a positive (height, width) tuple.")


def _resize_rgb(pixels: np.ndarray, size: Size) -> np.ndarray:
    height, width = size
    image = Image.fromarray(pixels, mode="RGB")
    resized = image.resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


@dataclass(frozen=True)
class Compose:
    """Apply transforms from left to right."""

    transforms: tuple[FrameTransform, ...]

    def __init__(self, transforms: Iterable[FrameTransform]) -> None:
        object.__setattr__(self, "transforms", tuple(transforms))

    def __call__(self, frame: Frame) -> Frame:
        output = frame
        for transform in self.transforms:
            output = transform(output)
        return output


@dataclass(frozen=True)
class ConvertRGB:
    """Convert grayscale or RGBA input into RGB."""

    def __call__(self, frame: Frame) -> Frame:
        return frame.with_pixels(frame.as_rgb(), color_space="RGB")


@dataclass(frozen=True)
class Resize:
    """Resize directly to ``(height, width)``."""

    size: Size

    def __post_init__(self) -> None:
        _validate_size(self.size)

    def __call__(self, frame: Frame) -> Frame:
        pixels = _resize_rgb(frame.as_rgb(), self.size)
        return frame.with_pixels(pixels, resize={"mode": "stretch", "size": self.size})


@dataclass(frozen=True)
class CenterCrop:
    """Crop the image center, optionally upscaling first to satisfy the target."""

    size: Size

    def __post_init__(self) -> None:
        _validate_size(self.size)

    def __call__(self, frame: Frame) -> Frame:
        target_h, target_w = self.size
        pixels = frame.as_rgb()
        height, width = pixels.shape[:2]
        scale = max(target_h / height, target_w / width, 1.0)
        if scale > 1.0:
            pixels = _resize_rgb(pixels, (round(height * scale), round(width * scale)))
            height, width = pixels.shape[:2]
        top = (height - target_h) // 2
        left = (width - target_w) // 2
        cropped = np.ascontiguousarray(pixels[top : top + target_h, left : left + target_w])
        return frame.with_pixels(cropped, crop={"mode": "center", "size": self.size})


@dataclass(frozen=True)
class Letterbox:
    """Resize without distortion and pad to ``(height, width)``."""

    size: Size
    color: int | tuple[int, int, int] = 0

    def __post_init__(self) -> None:
        _validate_size(self.size)

    def __call__(self, frame: Frame) -> Frame:
        target_h, target_w = self.size
        pixels = frame.as_rgb()
        height, width = pixels.shape[:2]
        scale = min(target_h / height, target_w / width)
        resized_h = max(1, round(height * scale))
        resized_w = max(1, round(width * scale))
        resized = _resize_rgb(pixels, (resized_h, resized_w))
        canvas = np.empty((target_h, target_w, 3), dtype=np.uint8)
        canvas[:] = self.color
        top = (target_h - resized_h) // 2
        left = (target_w - resized_w) // 2
        canvas[top : top + resized_h, left : left + resized_w] = resized
        return frame.with_pixels(
            canvas,
            resize={
                "mode": "letterbox",
                "size": self.size,
                "scale": scale,
                "offset": (top, left),
            },
        )
