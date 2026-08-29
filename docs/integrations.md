# Integration Recipes

EmbodiedLens owns visual capture and observation formatting. Upstream libraries still own their processors, checkpoints, action decoding, and robot control loops.

## OpenVLA with Transformers

The adapter returns an RGB `uint8` array and a formatted OpenVLA instruction prompt. The upstream processor converts the image and text to model tensors.

```python
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from embodied_lens import CameraRig, Lens, ObservationAdapter, OpenCVCamera

processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    trust_remote_code=True,
    low_cpu_mem_usage=True,
).to("cuda")

lens = Lens(
    CameraRig([OpenCVCamera(0, "front")]),
    adapter=ObservationAdapter.openvla("front"),
)

with lens:
    packet = lens.read(task="pick up the red block")
    image = Image.fromarray(packet.observation["image"])
    inputs = processor(packet.observation["instruction"], image).to("cuda")
    action = model.predict_action(**inputs, unnorm_key="your_dataset_key", do_sample=False)
```

The correct `unnorm_key`, device dtype, attention backend, and prompt details depend on the checkpoint and fine-tuning recipe. Validate them against the version of OpenVLA you deploy.

## LeRobot raw observations

LeRobot recognizes multiple HWC `uint8` camera arrays under `observation.images.<camera>`. EmbodiedLens produces that raw convention without importing PyTorch.

```python
from embodied_lens import ObservationAdapter

adapter = ObservationAdapter.lerobot("front", "wrist")
observation = adapter(bundle)

assert observation["observation.images.front"].dtype.name == "uint8"
assert observation["observation.images.front"].shape[-1] == 3
```

Feed these values into the environment or robot observation path that your LeRobot version preprocesses. A policy checkpoint still requires camera names that match its training features; change the adapter names or use upstream rename facilities.

## OpenPI client

OpenPI examples use embodiment-specific dictionary keys. Copy the exact keys from the checkpoint configuration and make the mapping visible at construction time.

```python
from embodied_lens import ObservationAdapter

adapter = ObservationAdapter.openpi(
    {
        "front": "observation/exterior_image_1_left",
        "wrist": "observation/wrist_image_left",
    },
    size=(224, 224),
)

observation = adapter(bundle)
result = policy.infer(observation)
```

The preset uses aspect-preserving letterboxing. Check the upstream policy configuration for required state vectors, masks, image sizes, and key names. EmbodiedLens supplies only the visual and prompt portion of the request.

## Custom NumPy or ONNX policy

```python
from embodied_lens import ObservationAdapter

adapter = ObservationAdapter.from_mapping(
    {"front": "pixel_values"},
    size=(256, 256),
    layout="CHW",
    dtype="float32",
    normalize="unit",
    batch=True,
    task_key=None,
    name="onnx-policy-v1",
)

outputs = session.run(None, adapter(bundle))
```

## ROS 2 bridge pattern

ROS 2 support is on the roadmap rather than hidden in the core package. A bridge should subscribe to `sensor_msgs/msg/Image` or `CompressedImage`, preserve the source timestamp and encoding, convert once to RGB, and expose the latest frame through `CameraSource.read()`.

Keep ROS executors outside EmbodiedLens. This lets the application choose callback groups, Quality of Service, and shutdown behavior instead of inheriting a second runtime policy.

## Integration checklist

- Confirm channel order with a red/blue calibration image.
- Confirm the checkpoint's exact camera keys and order.
- Confirm whether resize means stretch, crop, or pad.
- Confirm HWC versus CHW and whether a batch dimension is expected.
- Confirm `uint8`, `[0, 1]`, or checkpoint-specific normalization.
- Compare source timestamps on the same clock domain.
- Exercise cable removal, frozen transport, and delayed frames before enabling motion.
- Keep an independent emergency stop and robot-side safety limits.

