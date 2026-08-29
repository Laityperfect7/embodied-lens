import numpy as np
import pytest

from embodied_lens import Frame, FrameBundle, ImageBinding, ObservationAdapter, VisionSpec
from embodied_lens.errors import AdapterError


def bundle() -> FrameBundle:
    return FrameBundle(
        {
            "front": Frame(np.full((4, 6, 3), 255, dtype=np.uint8), "front", 0),
            "wrist": Frame(np.zeros((4, 6, 3), dtype=np.uint8), "wrist", 0),
        },
        task="close the drawer",
    )


def test_builtin_adapters_emit_stable_keys() -> None:
    raw = ObservationAdapter.raw("front")(bundle())
    assert set(raw) == {"front", "task"}
    lerobot = ObservationAdapter.lerobot("front", "wrist")(bundle())
    assert set(lerobot) == {
        "observation.images.front",
        "observation.images.wrist",
        "task",
    }
    openvla = ObservationAdapter.openvla()(bundle())
    assert openvla["instruction"] == (
        "In: What action should the robot take to close the drawer?\nOut:"
    )
    assert openvla["image"].shape == (4, 6, 3)
    openpi = ObservationAdapter.openpi({"wrist": "observation/wrist"}, (2, 2))(bundle())
    assert openpi["observation/wrist"].shape == (2, 2, 3)
    assert openpi["prompt"] == "close the drawer"


def test_custom_adapter_layout_dtype_normalization_batch_and_constants() -> None:
    spec = VisionSpec(
        name="policy-v3",
        bindings=(
            ImageBinding(
                source="front",
                key="pixels",
                size=(2, 3),
                layout="CHW",
                dtype="float32",
                normalize="unit",
                batch=True,
            ),
        ),
        task_key="language",
        constants={"camera_mask": [True]},
    )
    output = ObservationAdapter(spec)(bundle())
    assert output["pixels"].shape == (1, 3, 2, 3)
    assert output["pixels"].dtype == np.float32
    assert np.allclose(output["pixels"], 1.0)
    assert output["camera_mask"] == [True]
    assert output["language"] == "close the drawer"


def test_imagenet_normalization_and_mapping_factory() -> None:
    adapter = ObservationAdapter.from_mapping(
        {"front": "image"},
        dtype="float32",
        normalize="imagenet",
        task_key=None,
    )
    output = adapter(bundle())["image"]
    assert output.shape == (4, 6, 3)
    assert output.dtype == np.float32
    assert np.allclose(
        output[0, 0], [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]
    )


def test_missing_source_has_actionable_error() -> None:
    adapter = ObservationAdapter.raw("overhead")
    with pytest.raises(AdapterError, match="available sources"):
        adapter(bundle())


def test_binding_and_spec_validation() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        ImageBinding("", "key")
    with pytest.raises(ValueError, match="positive"):
        ImageBinding("front", "key", size=(0, 2))
    with pytest.raises(ValueError, match="float32"):
        ImageBinding("front", "key", normalize="unit")
    invalid_options = (
        ({"resize_mode": "warp"}, "resize mode"),
        ({"layout": "NHWC"}, "layout"),
        ({"dtype": "float16"}, "dtype"),
        ({"normalize": "clip"}, "normalization"),
    )
    for options, message in invalid_options:
        with pytest.raises(ValueError, match=message):
            ImageBinding("front", "key", **options)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="name"):
        VisionSpec("", (ImageBinding("front", "key"),))
    with pytest.raises(ValueError, match="at least one"):
        VisionSpec("empty", ())
    duplicate = (ImageBinding("front", "image"), ImageBinding("wrist", "image"))
    with pytest.raises(ValueError, match="unique"):
        VisionSpec("duplicate", duplicate)
    with pytest.raises(ValueError, match="task_template"):
        VisionSpec("task", (ImageBinding("front", "image"),), task_key="task", task_template="bad")
