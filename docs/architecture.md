# Architecture

EmbodiedLens isolates the model-facing visual contract from device-facing capture code. The design favors explicit data movement and inspectable metadata over framework magic.

## Data flow

1. A `CameraSource` produces a `Frame`.
2. `CameraRig` reads all sources concurrently and constructs a `FrameBundle`.
3. Per-source transforms return derived frames without changing capture identity.
4. `HealthMonitor` evaluates timing and image-content signals.
5. `ObservationAdapter` converts the bundle to a policy-specific dictionary.
6. `Lens` returns the observation, original bundle, and health report together.

## Core invariants

### Frame

- Pixels are contiguous NumPy arrays.
- Capture input uses `uint8` and either HW or HWC layout.
- Color adapters call `Frame.as_rgb()` before model-facing conversion.
- `source_id` is stable for the life of a source.
- `sequence` is non-negative and monotonically increases within a source session.
- `captured_at_ns` is expressed on a monotonic clock whenever software assigns it.
- Metadata mappings are read-only after construction.

EmbodiedLens treats pixel buffers as immutable. NumPy cannot guarantee deep immutability without forcing a copy at every boundary, so callers must not mutate a buffer after it is passed to `Frame`.

### FrameBundle

- Camera names are unique and non-empty.
- Every item is a validated `Frame`.
- Skew is the difference between the earliest and latest capture timestamp.
- The task is attached to the bundle so capture provenance and policy intent remain paired.

### Observation adapter

- Camera-to-key mappings are explicit.
- Resizing, layout, dtype, normalization, and batching are per binding.
- Missing required cameras fail with an actionable error.
- Framework tensors are not part of the core contract. Convert the returned contiguous NumPy arrays at the model boundary.

## Concurrency model

`CameraRig.read()` submits one blocking read per source to a bounded thread pool. This prevents a sequential capture loop from adding avoidable inter-camera delay while keeping the source interface synchronous and easy to implement.

The rig provides software synchronization, not hardware synchronization. A USB webcam frame stamped after `read()` returns cannot be aligned as tightly as cameras triggered by a common clock. Custom sources should retain hardware timestamps when those timestamps share a comparable clock domain.

The thread pool exists only while the rig is open. `close()` waits for active reads and closes sources in reverse order.

## Health model

The monitor separates warnings from errors:

| Signal | Default severity | Rationale |
| --- | --- | --- |
| Unusually dark frame | Warning | The scene may be valid but deserves telemetry. |
| Unusually bright frame | Warning | The scene may be valid but deserves telemetry. |
| Stale timestamp | Error | The observation does not represent current robot state. |
| Repeated content fingerprint | Error | The device or transport may be frozen. |
| Excess bundle skew | Error | Views may describe incompatible moments. |

Content fingerprints intentionally sample every eighth pixel. They are cheap failure detectors, not perceptual similarity metrics. Static workcells should increase `frozen_after` or disable strict rejection until motion-aware monitoring is available.

## Extension points

### New source

Subclass `CameraSource`, open resources in `open`, return `Frame` from `read`, and release resources in `close`. Imports for optional vendor packages should be lazy so importing `embodied_lens` never requires hardware SDKs.

### New transform

Implement `__call__(frame: Frame) -> Frame`. Prefer `frame.with_pixels(...)` to preserve capture identity and add transform metadata.

### New model contract

Prefer `VisionSpec` and `ImageBinding`. A custom adapter class is justified only when the target requires non-image state, temporal windows, tokenization, or another transformation that cannot be expressed by a declarative binding.

## Stability

The package follows semantic versioning after 1.0. During 0.x releases, public classes listed in `embodied_lens.__all__` are the intended API, but their signatures can change between minor releases with migration notes in `CHANGELOG.md`.

