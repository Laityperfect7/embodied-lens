"""Cheap visual health checks designed for robot control loops."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from embodied_lens.frame import FrameBundle


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Severity
    message: str
    source: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "source": self.source,
        }


@dataclass(frozen=True)
class HealthReport:
    diagnostics: tuple[Diagnostic, ...]
    metrics: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    @property
    def ok(self) -> bool:
        return not any(item.severity == Severity.ERROR for item in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "diagnostics": [item.to_dict() for item in self.diagnostics],
            "metrics": dict(self.metrics),
        }


class HealthMonitor:
    """Detect stale, frozen, dark, saturated, and poorly synchronized frames."""

    def __init__(
        self,
        *,
        max_age_ms: float = 500.0,
        max_skew_ms: float = 50.0,
        frozen_after: int = 15,
        dark_luma: float = 8.0,
        bright_luma: float = 247.0,
    ) -> None:
        if min(max_age_ms, max_skew_ms, dark_luma, bright_luma) < 0:
            raise ValueError("Health thresholds must be non-negative.")
        if frozen_after < 1:
            raise ValueError("frozen_after must be at least one.")
        self.max_age_ms = max_age_ms
        self.max_skew_ms = max_skew_ms
        self.frozen_after = frozen_after
        self.dark_luma = dark_luma
        self.bright_luma = bright_luma
        self._fingerprints: dict[str, str] = {}
        self._unchanged: dict[str, int] = {}

    def reset(self) -> None:
        self._fingerprints.clear()
        self._unchanged.clear()

    def inspect(self, bundle: FrameBundle, now_ns: int | None = None) -> HealthReport:
        current = time.monotonic_ns() if now_ns is None else now_ns
        diagnostics: list[Diagnostic] = []
        metrics: dict[str, float] = {"rig.skew_ms": bundle.skew_ms}
        if bundle.skew_ms > self.max_skew_ms:
            diagnostics.append(
                Diagnostic(
                    code="rig.skew",
                    severity=Severity.ERROR,
                    message=(
                        f"Frame skew is {bundle.skew_ms:.2f} ms; "
                        f"limit is {self.max_skew_ms:.2f} ms."
                    ),
                )
            )

        for name, frame in bundle.frames.items():
            age = frame.age_ms(current)
            rgb = frame.as_rgb()
            luma = float(np.mean(rgb, dtype=np.float64))
            metrics[f"{name}.age_ms"] = age
            metrics[f"{name}.luma_mean"] = luma
            if age > self.max_age_ms:
                diagnostics.append(
                    Diagnostic(
                        code="frame.stale",
                        severity=Severity.ERROR,
                        message=f"Frame age is {age:.2f} ms; limit is {self.max_age_ms:.2f} ms.",
                        source=name,
                    )
                )
            if luma < self.dark_luma:
                diagnostics.append(
                    Diagnostic(
                        code="frame.dark",
                        severity=Severity.WARNING,
                        message=f"Mean luminance is unusually low ({luma:.2f}).",
                        source=name,
                    )
                )
            elif luma > self.bright_luma:
                diagnostics.append(
                    Diagnostic(
                        code="frame.bright",
                        severity=Severity.WARNING,
                        message=f"Mean luminance is unusually high ({luma:.2f}).",
                        source=name,
                    )
                )

            fingerprint = frame.fingerprint()
            unchanged = (
                self._unchanged.get(name, 0) + 1
                if self._fingerprints.get(name) == fingerprint
                else 0
            )
            self._fingerprints[name] = fingerprint
            self._unchanged[name] = unchanged
            metrics[f"{name}.unchanged_frames"] = float(unchanged)
            if unchanged >= self.frozen_after:
                diagnostics.append(
                    Diagnostic(
                        code="frame.frozen",
                        severity=Severity.ERROR,
                        message=f"Image content has not changed for {unchanged + 1} frames.",
                        source=name,
                    )
                )
        return HealthReport(tuple(diagnostics), metrics)
