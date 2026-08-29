"""Build a framework-neutral batched CHW float observation."""

from embodied_lens import CameraRig, Lens, ObservationAdapter, SyntheticCamera


def main() -> None:
    adapter = ObservationAdapter.from_mapping(
        {"front": "pixel_values"},
        size=(256, 256),
        layout="CHW",
        dtype="float32",
        normalize="unit",
        batch=True,
        task_key="language_instruction",
        name="example-policy-v1",
    )
    with Lens(CameraRig([SyntheticCamera("front")]), adapter=adapter) as lens:
        packet = lens.read("move to the blue marker")
        print(packet.observation["pixel_values"].shape)
        print(packet.observation["language_instruction"])


if __name__ == "__main__":
    main()
