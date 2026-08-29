# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project intends to follow [Semantic Versioning](https://semver.org/) after 1.0.

## [Unreleased]

### Planned

- Community-tested camera backends and model observation presets.
- A versioned record/replay format that preserves capture timing.

## [0.1.0] - 2026-08-29

### Added

- `Frame` and `FrameBundle` visual data contracts.
- Concurrent software-synchronized `CameraRig` capture.
- Synthetic, image-folder, and optional OpenCV sources.
- Composable RGB, resize, center-crop, and letterbox transforms.
- Declarative observation specs and adapters for raw, LeRobot, OpenVLA, OpenPI, and custom contracts.
- Stale, frozen, exposure, and camera-skew diagnostics.
- High-level `Lens` facade, hardware-free demo, runtime doctor, examples, and documentation.

[Unreleased]: https://github.com/Laityperfect7/embodied-lens/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Laityperfect7/embodied-lens/releases/tag/v0.1.0

