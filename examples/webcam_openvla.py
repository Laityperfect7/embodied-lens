"""Capture one webcam and prepare an OpenVLA Transformers request."""

from PIL import Image

from embodied_lens import CameraRig, Lens, ObservationAdapter, OpenCVCamera


def main() -> None:
    lens = Lens(
        CameraRig([OpenCVCamera(0, source_id="front")]),
        adapter=ObservationAdapter.openvla("front"),
    )
    with lens:
        packet = lens.read(task="pick up the red block")
        image = Image.fromarray(packet.observation["image"])
        prompt = packet.observation["instruction"]
        print(f"Image: {image.size}; prompt: {prompt!r}; healthy: {packet.health.ok}")


if __name__ == "__main__":
    main()
