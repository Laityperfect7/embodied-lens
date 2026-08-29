# Contributing

Thank you for helping make VLA visual inputs less fragile. EmbodiedLens values small interfaces, hardware-independent tests, and claims that can be reproduced.

## Before opening a pull request

1. Search existing issues and discussions.
2. Open an issue first for a new public API, runtime dependency, or hardware family.
3. Keep policy-specific code at the adapter boundary.
4. Add a synthetic fixture or mocked backend; CI cannot depend on attached hardware.
5. Document timestamp origin, pixel encoding, ownership, and copy behavior for new sources.

## Development setup

```bash
git clone https://github.com/Laityperfect7/embodied-lens.git
cd embodied-lens
python -m venv .venv
python -m pip install -e ".[dev]"
```

Run the same checks used by CI:

```bash
pytest --cov=embodied_lens --cov-report=term-missing
ruff check .
ruff format --check .
mypy src
```

## Design rules

- Keep required dependencies minimal. Device and framework packages belong in optional extras.
- Import optional dependencies lazily and raise an actionable project exception.
- Use HWC RGB `uint8` at the capture boundary unless a new typed frame contract is approved.
- Preserve capture timestamps and sequence numbers through transforms.
- Prefer a declarative `VisionSpec` to a policy-specific adapter class.
- Do not silently duplicate the last frame when a source is exhausted.
- Do not make safety claims that exceed the implementation or evidence.

## Device reports

Include:

- operating system and Python version;
- device model, connection type, resolution, and requested frame rate;
- backend package and version;
- measured capture behavior and timestamp source;
- a minimal reproduction using `CameraSource` directly;
- logs with credentials, stream URLs, and identifying imagery removed.

## Commit and pull request scope

Use focused, imperative commit messages such as `feat: add shared-memory source` or `fix: preserve alpha-free RGB layout`. Pull requests should explain the failure mode, the chosen contract, and how the test would have failed before the change.

By contributing, you agree that your contribution is licensed under the project MIT License.

