<p align="center">
  <img src="assets/banner.svg" alt="EmbodiedLens — one camera API for every VLA stack" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Laityperfect7/embodied-lens/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Laityperfect7/embodied-lens/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10–3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-3b82f6.svg">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22c55e.svg"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Code style: Ruff" src="https://img.shields.io/badge/code%20style-ruff-d7ff64.svg"></a>
</p>

**EmbodiedLens is a portable visual ingress layer for Vision-Language-Action systems.** It gives cameras, recorded data, simulators, and model clients one small contract: synchronized RGB frames in, validated model observations out.

```text
camera / video / sim → synchronize → transform → inspect → adapt → VLA policy
```

> **Project status:** v0.1 is an alpha release. The core contracts are tested and useful for prototypes; hardware support and model presets will expand before a stable 1.0 API.

## Why this exists

A VLA demo can fail before the model sees a single token. One camera returns BGR, another stalls, the wrist feed is 140 ms late, and a checkpoint silently expects different names, sizes, or layouts. These failures are usually spread across robot drivers, notebook cells, and policy-specific glue.

EmbodiedLens moves that glue into a visible, testable boundary:

- **Portable core:** NumPy and Pillow are the only required runtime dependencies.
- **Multi-camera by default:** concurrent capture, named views, monotonic timestamps, and explicit skew limits.
- **Model-ready adapters:** presets for LeRobot raw observations, OpenVLA Transformers input, and explicitly mapped OpenPI client observations.
- **Fail-aware observations:** stale, frozen, dark, bright, and desynchronized feeds are reported before an action is executed.
- **Embeddable API:** no daemon, global state, framework lock-in, or mandatory GPU runtime.
- **Bring your own source:** implement three small methods to connect a simulator, ROS bridge, vendor SDK, or shared-memory stream.

## Thirty-second start

```bash
git clone https://github.com/Laityperfect7/embodied-lens.git
cd embodied-lens
python -m pip install -e .
embodied-lens demo --frames 2 --cameras 2
```

The demo needs no camera or model weights. It exercises a two-camera LeRobot-style pipeline and prints observation shapes, timing skew, luminance, and health diagnostics.

Use a real webcam by installing the optional backend:

```bash
python -m pip install -e ".[opencv]"
```

```python
from embodied_lens import CameraRig, Lens, ObservationAdapter, OpenCVCamera

lens = Lens(
    rig=CameraRig(
        [
            OpenCVCamera(0, source_id="front", width=640, height=480),
            OpenCVCamera(1, source_id="wrist", width=640, height=480),
        ],
        max_skew_ms=50,
    ),
    adapter=ObservationAdapter.lerobot("front", "wrist"),
    strict_health=True,
)

with lens:
    packet = lens.read(task="place the red block in the tray")
    observation = packet.observation
    # observation["observation.images.front"] -> HWC uint8
    # observation["observation.images.wrist"] -> HWC uint8
```

## One pipeline, different policies

The capture layer stays fixed. Only the final observation contract changes.

```python
from embodied_lens import ObservationAdapter

lerobot = ObservationAdapter.lerobot("front", "wrist")
openvla = ObservationAdapter.openvla("front")
openpi = ObservationAdapter.openpi(
    {
        "front": "observation/exterior_image_1_left",
        "wrist": "observation/wrist_image_left",
    }
)
```

| Adapter | Output contract | Image behavior |
| --- | --- | --- |
| `raw` | Named NumPy arrays + task | HWC RGB `uint8` |
| `lerobot` | `observation.images.<camera>` + task | HWC RGB `uint8`, ready for LeRobot observation preprocessing |
| `openvla` | `image` + formatted `instruction` | HWC RGB `uint8`; convert with `PIL.Image.fromarray` for the Transformers processor |
| `openpi` | User-supplied checkpoint keys + `prompt` | 224×224 RGB `uint8` with aspect-preserving padding by default |
| `from_mapping` | Any camera-to-key mapping | Configurable size, HWC/CHW, dtype, normalization, and batch dimension |

Model repositories evolve, and OpenPI keys are embodiment-specific. EmbodiedLens therefore makes the OpenPI mapping explicit instead of pretending one global schema exists. See [integration recipes](docs/integrations.md) for end-to-end snippets.

## Build a custom observation contract

```python
from embodied_lens import ImageBinding, ObservationAdapter, VisionSpec

policy_input = ObservationAdapter(
    VisionSpec(
        name="my-policy-v1",
        bindings=(
            ImageBinding(
                source="front",
                key="pixel_values",
                size=(256, 256),
                layout="CHW",
                dtype="float32",
                normalize="unit",
                batch=True,
            ),
        ),
        task_key="language_instruction",
        constants={"camera_mask": [True]},
    )
)
```

The spec is ordinary Python and intentionally serializable in spirit. There is no hidden preprocessing graph: every resize, layout change, cast, normalization, and inserted batch dimension is declared at the boundary.

## Architecture

```mermaid
flowchart LR
    A[CameraSource] --> D[CameraRig]
    B[Video / images] --> D
    C[Simulator / custom SDK] --> D
    D -->|FrameBundle| E[Transforms]
    E --> F[HealthMonitor]
    F -->|diagnostics| G{strict?}
    G -->|healthy| H[ObservationAdapter]
    G -->|unhealthy| I[fail closed]
    H --> J[OpenVLA]
    H --> K[LeRobot]
    H --> L[OpenPI client]
    H --> M[Custom policy]
```

The important boundary is `FrameBundle`: named HWC RGB `uint8` frames, monotonic capture timestamps, sequence numbers, and provenance metadata. Model-specific choices happen after this boundary, not inside camera drivers.

Read the [architecture notes](docs/architecture.md) for invariants, threading behavior, and extension points.

## Sources and transforms

Built-in sources:

- `SyntheticCamera` — deterministic moving calibration pattern for CI and bring-up.
- `ImageFolderSource` — sorted finite or looping image sequences.
- `OpenCVCamera` — webcams, video files, and stream URLs through an optional backend.
- `CameraSource` — a minimal base class for application-specific integrations.

Built-in transforms preserve capture identity and add provenance metadata:

- `ConvertRGB`
- `Resize`
- `CenterCrop`
- `Letterbox`
- `Compose`

## Health is part of the observation

Every `LensPacket` carries a `HealthReport`. Warnings describe exposure problems; errors describe conditions that can invalidate a policy decision, such as a stale feed, a frozen image, or excess camera skew.

```python
packet = lens.read(task="open the drawer")

if not packet.health.ok:
    robot.stop()
    logger.error(packet.health.to_dict())
```

Set `strict_health=True` to make the lens raise before it emits an unhealthy observation. This is a guardrail, not a robot safety system: production deployments still require independent motion limits, collision handling, emergency stops, and task-specific validation.

## Extending EmbodiedLens

A custom source needs a stable ID and one `read` implementation:

```python
from embodied_lens import CameraSource, Frame


class SharedMemoryCamera(CameraSource):
    def read(self, timeout_s=None):
        self._require_open()
        rgb, sequence, timestamp_ns = read_shared_buffer(timeout_s)
        return Frame(rgb, self.source_id, sequence, timestamp_ns)
```

Use the same pattern for ROS 2 subscribers, RealSense pipelines, simulator render buffers, GStreamer appsinks, or vendor camera SDKs. Hardware-triggered implementations should preserve device timestamps when they share a monotonic clock.

## What EmbodiedLens does not do

- It does not train, fine-tune, serve, or evaluate a VLA model.
- It does not calibrate camera intrinsics or hand-eye transforms.
- It does not replace ROS, LeRobot, OpenVLA, or OpenPI.
- It does not claim hard real-time or safety certification.

Those boundaries keep the core small enough to embed and make failures easier to locate.

## Development

```bash
python -m pip install -e ".[dev]"
pytest --cov=embodied_lens --cov-report=term-missing
ruff check .
mypy src
```

The test suite includes no-network, no-camera paths and mocked device backends. CI runs on Linux, macOS, and Windows across supported Python versions.

## Roadmap

The near-term priorities are:

1. ROS 2 `sensor_msgs/Image` and `CompressedImage` bridge package.
2. RealSense RGB-D and calibrated multi-view metadata.
3. Shared-memory and GStreamer sources for low-copy edge deployment.
4. Record/replay bundles with timing preserved.
5. Versioned community presets validated against upstream model releases.

See [ROADMAP.md](ROADMAP.md) for acceptance criteria and the stability plan.

## Contributing

Small, hardware-independent contributions are especially welcome: camera adapters, observation presets backed by upstream examples, better diagnostics, and reproducible device reports. Read [CONTRIBUTING.md](CONTRIBUTING.md), open a focused issue, and include a synthetic or mocked test with every device integration.

## Upstream projects

EmbodiedLens is an independent interoperability layer inspired by the public interfaces of:

- [OpenVLA](https://github.com/openvla/openvla)
- [LeRobot](https://github.com/huggingface/lerobot)
- [OpenPI](https://github.com/Physical-Intelligence/openpi)
- [ROS 2 sensor messages](https://docs.ros.org/en/rolling/p/sensor_msgs/)

No affiliation or compatibility endorsement is implied. Their names and trademarks belong to their respective owners.

## License

[MIT](LICENSE) © 2026 EmbodiedLens contributors.
