"""Prepare two named cameras using LeRobot's raw observation convention."""

from embodied_lens import CameraRig, Lens, ObservationAdapter, OpenCVCamera


def main() -> None:
    sources = [
        OpenCVCamera(0, source_id="front", width=640, height=480),
        OpenCVCamera(1, source_id="wrist", width=640, height=480),
    ]
    lens = Lens(
        CameraRig(sources, max_skew_ms=50),
        adapter=ObservationAdapter.lerobot("front", "wrist"),
        strict_health=True,
    )
    with lens:
        packet = lens.read(task="place the object in the tray")
        for key, value in packet.observation.items():
            print(key, getattr(value, "shape", value))


if __name__ == "__main__":
    main()
