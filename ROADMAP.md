# Roadmap

The roadmap prioritizes dependable visual transport and transparent model contracts. It does not expand EmbodiedLens into a model-training or robot-control framework.

## 0.2 — More ways to connect

- ROS 2 bridge for `sensor_msgs/Image` and `CompressedImage`.
- Shared-memory source with a latest-frame backpressure policy.
- GStreamer appsink source for edge and network cameras.
- Device capability reporting in `embodied-lens doctor`.

Acceptance criteria: every backend is optional, lazily imported, tested without physical hardware, and documents timestamp semantics.

## 0.3 — Reproducible observation replay

- Record RGB frames, tasks, sequence IDs, timestamps, and transform metadata.
- Replay at original rate, maximum rate, or a deterministic stepped rate.
- Verify recorded bundle integrity with checksums.
- Export a minimal manifest that downstream dataset tools can inspect.

Acceptance criteria: a captured multi-camera session reproduces the same adapted arrays byte-for-byte when transforms and package versions are held constant.

## 0.4 — Calibrated and depth-aware metadata

- RealSense RGB-D source.
- Typed depth frames without weakening the RGB contract.
- Camera intrinsics and extrinsics as versioned metadata.
- Alignment diagnostics without embedding a calibration solver.

Acceptance criteria: invalid units, shapes, and calibration identifiers fail at the data boundary.

## 0.5 — Preset conformance

- Machine-readable preset versions.
- Upstream fixture tests for selected OpenVLA, LeRobot, and OpenPI configurations.
- Compatibility table generated from the same fixtures used in CI.
- Deprecation warnings and migration helpers for changed upstream contracts.

Acceptance criteria: every advertised preset names the upstream commit or release used for validation.

## 1.0 — Stable visual boundary

- Stable public types and exception hierarchy.
- Documented threading, copying, and latency behavior.
- Linux, macOS, and Windows support policy.
- A security review of image decoding and network-stream examples.
- At least two independently maintained hardware integrations.

## Explicit non-goals

- VLA architecture implementation or training.
- Action decoding and robot command transport.
- Hard real-time scheduling.
- Functional-safety certification.
- A universal camera calibration algorithm.

