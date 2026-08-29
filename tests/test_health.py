import numpy as np
import pytest

from embodied_lens import Frame, FrameBundle, HealthMonitor, Severity


def make_bundle(
    value: int = 100, front_ts: int = 1_000_000_000, wrist_ts: int = 1_000_000_000
) -> FrameBundle:
    return FrameBundle(
        {
            "front": Frame(np.full((8, 8, 3), value, np.uint8), "front", 0, front_ts),
            "wrist": Frame(np.full((8, 8, 3), value, np.uint8), "wrist", 0, wrist_ts),
        }
    )


def test_healthy_bundle_reports_metrics() -> None:
    report = HealthMonitor().inspect(make_bundle(), now_ns=1_000_000_000)
    assert report.ok
    assert report.diagnostics == ()
    assert report.metrics["front.luma_mean"] == 100.0
    assert report.to_dict()["ok"] is True
    with pytest.raises(TypeError):
        report.metrics["bad"] = 1  # type: ignore[index]


def test_stale_and_skew_are_errors() -> None:
    monitor = HealthMonitor(max_age_ms=10, max_skew_ms=1)
    report = monitor.inspect(
        make_bundle(front_ts=1_000_000_000, wrist_ts=1_005_000_000),
        now_ns=1_020_000_000,
    )
    codes = {item.code for item in report.diagnostics}
    assert {"rig.skew", "frame.stale"}.issubset(codes)
    assert not report.ok
    assert all(item.severity == Severity.ERROR for item in report.diagnostics)


@pytest.mark.parametrize(("value", "code"), [(0, "frame.dark"), (255, "frame.bright")])
def test_exposure_warnings_do_not_fail_report(value: int, code: str) -> None:
    report = HealthMonitor().inspect(make_bundle(value), now_ns=1_000_000_000)
    assert report.ok
    assert {item.code for item in report.diagnostics} == {code}


def test_frozen_detection_and_reset() -> None:
    monitor = HealthMonitor(frozen_after=1)
    first = monitor.inspect(make_bundle(), now_ns=1_000_000_000)
    second = monitor.inspect(make_bundle(), now_ns=1_000_000_000)
    assert first.ok
    assert not second.ok
    assert {item.code for item in second.diagnostics} == {"frame.frozen"}
    monitor.reset()
    assert monitor.inspect(make_bundle(), now_ns=1_000_000_000).ok


def test_monitor_validates_thresholds() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        HealthMonitor(max_age_ms=-1)
    with pytest.raises(ValueError, match="at least one"):
        HealthMonitor(frozen_after=0)
