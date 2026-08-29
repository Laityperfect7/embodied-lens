"""Declarative observation adapters for VLA input contracts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from embodied_lens.errors import AdapterError
from embodied_lens.frame import FrameBundle
from embodied_lens.transforms import Letterbox, Resize

Layout = Literal["HWC", "CHW"]
DataType = Literal["uint8", "float32"]
Normalization = Literal["none", "unit", "imagenet"]
ResizeMode = Literal["stretch", "letterbox"]
Size = tuple[int, int]


@dataclass(frozen=True)
class ImageBinding:
    """Map one camera to one model-facing observation key."""

    source: str
    key: str
    size: Size | None = None
    resize_mode: ResizeMode = "stretch"
    layout: Layout = "HWC"
    dtype: DataType = "uint8"
    normalize: Normalization = "none"
    batch: bool = False

    def __post_init__(self) -> None:
        if not self.source.strip() or not self.key.strip():
            raise ValueError("ImageBinding source and key cannot be empty.")
        if self.size is not None and (self.size[0] <= 0 or self.size[1] <= 0):
            raise ValueError("ImageBinding size must be positive.")
        if self.resize_mode not in ("stretch", "letterbox"):
            raise ValueError(f"Unsupported resize mode: {self.resize_mode!r}.")
        if self.layout not in ("HWC", "CHW"):
            raise ValueError(f"Unsupported image layout: {self.layout!r}.")
        if self.dtype not in ("uint8", "float32"):
            raise ValueError(f"Unsupported image dtype: {self.dtype!r}.")
        if self.normalize not in ("none", "unit", "imagenet"):
            raise ValueError(f"Unsupported normalization: {self.normalize!r}.")
        if self.normalize != "none" and self.dtype != "float32":
            raise ValueError("Normalized bindings require dtype='float32'.")


@dataclass(frozen=True)
class VisionSpec:
    """A versionable observation contract."""

    name: str
    bindings: tuple[ImageBinding, ...]
    task_key: str | None = None
    task_template: str = "{task}"
    constants: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("VisionSpec name cannot be empty.")
        if not self.bindings:
            raise ValueError("VisionSpec requires at least one image binding.")
        keys = [binding.key for binding in self.bindings]
        if len(keys) != len(set(keys)):
            raise ValueError("VisionSpec output keys must be unique.")
        if self.task_key is not None and "{task}" not in self.task_template:
            raise ValueError("VisionSpec task_template must contain '{task}'.")
        object.__setattr__(self, "constants", MappingProxyType(dict(self.constants or {})))


class ObservationAdapter:
    """Turn a FrameBundle into a plain dictionary accepted by downstream code."""

    def __init__(self, spec: VisionSpec) -> None:
        self.spec = spec

    def __call__(self, bundle: FrameBundle) -> dict[str, Any]:
        observation: dict[str, Any] = dict(self.spec.constants)
        for binding in self.spec.bindings:
            try:
                frame = bundle.frames[binding.source]
            except KeyError as exc:
                raise AdapterError(
                    f"Spec {self.spec.name!r} requires source {binding.source!r}; "
                    f"available sources: {sorted(bundle.frames)}."
                ) from exc
            if binding.size is not None and (frame.height, frame.width) != binding.size:
                transform = (
                    Letterbox(binding.size)
                    if binding.resize_mode == "letterbox"
                    else Resize(binding.size)
                )
                frame = transform(frame)
            pixels: NDArray[Any] = frame.as_rgb()
            if binding.dtype == "float32":
                pixels = pixels.astype(np.float32, copy=False)
            if binding.normalize == "unit":
                pixels = pixels / np.float32(255.0)
            elif binding.normalize == "imagenet":
                pixels = pixels / np.float32(255.0)
                mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
                pixels = (pixels - mean) / std
            if binding.layout == "CHW":
                pixels = np.transpose(pixels, (2, 0, 1))
            if binding.batch:
                pixels = np.expand_dims(pixels, axis=0)
            observation[binding.key] = np.ascontiguousarray(pixels)
        if self.spec.task_key is not None:
            observation[self.spec.task_key] = self.spec.task_template.format(task=bundle.task)
        return observation

    @classmethod
    def raw(cls, *sources: str) -> ObservationAdapter:
        """Keep named HWC uint8 arrays and include ``task``."""
        names = sources or ("front",)
        return cls(
            VisionSpec(
                name="raw-v1",
                bindings=tuple(ImageBinding(source=name, key=name) for name in names),
                task_key="task",
            )
        )

    @classmethod
    def lerobot(cls, *sources: str) -> ObservationAdapter:
        """Emit LeRobot's raw multi-camera observation convention."""
        names = sources or ("front",)
        return cls(
            VisionSpec(
                name="lerobot-raw-v1",
                bindings=tuple(
                    ImageBinding(source=name, key=f"observation.images.{name}") for name in names
                ),
                task_key="task",
            )
        )

    @classmethod
    def openvla(cls, source: str = "front") -> ObservationAdapter:
        """Emit an RGB image and the canonical OpenVLA instruction prompt."""
        return cls(
            VisionSpec(
                name="openvla-transformers-v1",
                bindings=(ImageBinding(source=source, key="image"),),
                task_key="instruction",
                task_template="In: What action should the robot take to {task}?\nOut:",
            )
        )

    @classmethod
    def openpi(
        cls,
        source_to_key: Mapping[str, str] | None = None,
        size: Size = (224, 224),
    ) -> ObservationAdapter:
        """Emit explicitly mapped OpenPI-style uint8 image keys.

        OpenPI checkpoints use embodiment-specific key names, so callers should
        pass the mapping from their model configuration instead of relying on an
        unsafe global default.
        """
        mapping = dict(source_to_key or {"front": "observation/image"})
        return cls(
            VisionSpec(
                name="openpi-client-v1",
                bindings=tuple(
                    ImageBinding(source=source, key=key, size=size, resize_mode="letterbox")
                    for source, key in mapping.items()
                ),
                task_key="prompt",
            )
        )

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, str],
        *,
        size: Size | None = None,
        layout: Layout = "HWC",
        dtype: DataType = "uint8",
        normalize: Normalization = "none",
        resize_mode: ResizeMode = "stretch",
        batch: bool = False,
        task_key: str | None = "task",
        name: str = "custom-v1",
    ) -> ObservationAdapter:
        bindings: Iterable[ImageBinding] = (
            ImageBinding(
                source=source,
                key=key,
                size=size,
                resize_mode=resize_mode,
                layout=layout,
                dtype=dtype,
                normalize=normalize,
                batch=batch,
            )
            for source, key in mapping.items()
        )
        return cls(VisionSpec(name=name, bindings=tuple(bindings), task_key=task_key))
