# Capture Recipes

## Deterministic CI

Use synthetic cameras to test an entire observation path without conditional skips or device access.

```python
from embodied_lens import CameraRig, Lens, SyntheticCamera

with Lens(CameraRig([SyntheticCamera("front")])) as lens:
    packets = [lens.read("test task") for _ in range(3)]
```

## Recorded image sequence

```python
from embodied_lens import CameraRig, ImageFolderSource, Lens

source = ImageFolderSource("./episode/front", source_id="front", loop=False)
with Lens(CameraRig([source])) as lens:
    for _ in range(100):
        packet = lens.read("replay task")
```

Finite sources raise `SourceExhausted`. Catch it at the episode boundary instead of converting it into a duplicated last frame.

## Per-camera transforms

```python
from embodied_lens import CenterCrop, Compose, ConvertRGB, Letterbox, Lens

lens = Lens(
    rig,
    transforms={
        "front": Compose([ConvertRGB(), Letterbox((224, 224))]),
        "wrist": Compose([ConvertRGB(), CenterCrop((224, 224))]),
    },
)
```

Transforms add their choices to frame metadata, which makes observation debugging more useful than a final array shape alone.

## Strict deployment guard

```python
from embodied_lens import HealthMonitor, Lens

lens = Lens(
    rig,
    health=HealthMonitor(
        max_age_ms=150,
        max_skew_ms=35,
        frozen_after=20,
    ),
    strict_health=True,
)
```

Tune thresholds using recorded telemetry from the actual hardware. A static camera can legitimately produce identical sampled pixels for many frames.

