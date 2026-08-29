import json
import time

import numpy as np
import pytest

from embodied_lens import CameraRig, Frame, HealthMonitor, Lens, ObservationAdapter, Resize
from embodied_lens.cli import main
from embodied_lens.errors import HealthCheckError, SynchronizationError
from embodied_lens.sources import CameraSource, SyntheticCamera


class FixedSource(CameraSource):
    def __init__(self, source_id: str, timestamp: int, value: int = 100) -> None:
        super().__init__(source_id)
        self.timestamp = timestamp
        self.value = value

    def read(self, timeout_s: float | None = None) -> Frame:
        del timeout_s
        self._require_open()
        return Frame(np.full((4, 4, 3), self.value, np.uint8), self.source_id, 0, self.timestamp)


def test_rig_and_lens_end_to_end() -> None:
    rig = CameraRig([SyntheticCamera("front"), SyntheticCamera("wrist")], max_skew_ms=100)
    lens = Lens(
        rig,
        adapter=ObservationAdapter.lerobot("front", "wrist"),
        transforms={"front": Resize((32, 48))},
    )
    with lens:
        packet = lens.read("pick up the block")
    assert packet.observation["observation.images.front"].shape == (32, 48, 3)
    assert packet.observation["observation.images.wrist"].shape == (240, 320, 3)
    assert packet.observation["task"] == "pick up the block"
    assert packet.health.ok


def test_rig_validation_and_closed_read() -> None:
    with pytest.raises(ValueError, match="at least one"):
        CameraRig([])
    with pytest.raises(ValueError, match="unique"):
        CameraRig([SyntheticCamera("same"), SyntheticCamera("same")])
    with pytest.raises(ValueError, match="non-negative"):
        CameraRig([SyntheticCamera()], max_skew_ms=-1)
    rig = CameraRig([SyntheticCamera()])
    with pytest.raises(RuntimeError, match="not open"):
        rig.read()
    with pytest.raises(ValueError, match="unknown sources"):
        Lens(rig, transforms={"missing": Resize((2, 2))})


def test_rig_rejects_timestamp_skew() -> None:
    rig = CameraRig([FixedSource("a", 0), FixedSource("b", 5_000_000)], max_skew_ms=1)
    with rig, pytest.raises(SynchronizationError, match="exceeds"):
        rig.read()


def test_rig_iterator_limit() -> None:
    rig = CameraRig([SyntheticCamera()])
    with rig:
        bundles = list(rig.bundles(task="go", limit=2))
    assert len(bundles) == 2
    assert all(item.task == "go" for item in bundles)


def test_strict_lens_rejects_unhealthy_frame() -> None:
    timestamp = time.monotonic_ns()
    rig = CameraRig([FixedSource("front", timestamp, value=0)])
    lens = Lens(
        rig,
        health=HealthMonitor(frozen_after=10, max_age_ms=10_000),
        strict_health=True,
    )
    with lens:
        assert lens.read().health.ok  # Darkness is a warning, not a hard failure.
        with pytest.raises(HealthCheckError, match="frozen"):
            lens.health.frozen_after = 1
            lens.read()


def test_cli_doctor_and_demo(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    doctor = json.loads(capsys.readouterr().out)
    assert doctor["embodied_lens"] == "0.1.0"
    assert main(["demo", "--frames", "1", "--cameras", "1"]) == 0
    demo = json.loads(capsys.readouterr().out)
    assert demo["health"]["ok"] is True


def test_cli_rejects_non_positive_counts() -> None:
    with pytest.raises(SystemExit):
        main(["demo", "--frames", "0"])
