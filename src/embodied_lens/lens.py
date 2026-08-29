"""The high-level EmbodiedLens facade."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from embodied_lens.adapters import ObservationAdapter
from embodied_lens.errors import HealthCheckError
from embodied_lens.frame import FrameBundle
from embodied_lens.health import HealthMonitor, HealthReport
from embodied_lens.rig import CameraRig
from embodied_lens.transforms import FrameTransform


@dataclass(frozen=True)
class LensPacket:
    """One ready-to-consume observation plus its provenance and health report."""

    bundle: FrameBundle
    observation: Mapping[str, Any]
    health: HealthReport


class Lens:
    """Capture, transform, validate, and adapt visual observations."""

    def __init__(
        self,
        rig: CameraRig,
        adapter: ObservationAdapter | None = None,
        *,
        transforms: Mapping[str, FrameTransform] | None = None,
        health: HealthMonitor | None = None,
        strict_health: bool = False,
    ) -> None:
        self.rig = rig
        self.adapter = adapter or ObservationAdapter.raw(
            *(source.source_id for source in rig.sources)
        )
        self.transforms = dict(transforms or {})
        known = {source.source_id for source in rig.sources}
        unknown = set(self.transforms).difference(known)
        if unknown:
            raise ValueError(f"Transforms reference unknown sources: {sorted(unknown)}")
        self.health = health or HealthMonitor(
            max_skew_ms=rig.max_skew_ms if rig.max_skew_ms is not None else 50.0
        )
        self.strict_health = strict_health

    def open(self) -> None:
        self.health.reset()
        self.rig.open()

    def read(self, task: str = "", timeout_s: float | None = None) -> LensPacket:
        bundle = self.rig.read(task=task, timeout_s=timeout_s)
        if self.transforms:
            transformed = {
                name: self.transforms[name](frame) if name in self.transforms else frame
                for name, frame in bundle.frames.items()
            }
            bundle = FrameBundle(frames=transformed, task=bundle.task, metadata=bundle.metadata)
        report = self.health.inspect(bundle)
        if self.strict_health and not report.ok:
            codes = ", ".join(item.code for item in report.diagnostics)
            raise HealthCheckError(f"Observation rejected by strict health policy: {codes}")
        observation = self.adapter(bundle)
        return LensPacket(bundle=bundle, observation=observation, health=report)

    def close(self) -> None:
        self.rig.close()

    def __enter__(self) -> Lens:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
