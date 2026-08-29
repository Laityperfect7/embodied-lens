"""Command-line diagnostics and hardware-free demo."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
from collections.abc import Sequence
from typing import Any

import numpy as np
import PIL

from embodied_lens import __version__
from embodied_lens.adapters import ObservationAdapter
from embodied_lens.lens import Lens
from embodied_lens.rig import CameraRig
from embodied_lens.sources import SyntheticCamera


def _shape_summary(observation: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in observation.items():
        if isinstance(value, np.ndarray):
            summary[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        else:
            summary[key] = value
    return summary


def _demo(args: argparse.Namespace) -> int:
    sources = [
        SyntheticCamera(
            source_id=f"camera_{index}",
            size=(args.height, args.width),
            realtime=args.realtime,
        )
        for index in range(args.cameras)
    ]
    adapter = ObservationAdapter.lerobot(*(source.source_id for source in sources))
    lens = Lens(CameraRig(sources, max_skew_ms=100.0), adapter=adapter)
    with lens:
        for index in range(args.frames):
            packet = lens.read(task=args.task)
            output = {
                "frame": index,
                "observation": _shape_summary(dict(packet.observation)),
                "health": packet.health.to_dict(),
            }
            print(json.dumps(output, indent=2))
    return 0


def _doctor(_: argparse.Namespace) -> int:
    optional = {
        "opencv": importlib.util.find_spec("cv2") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
    }
    report = {
        "embodied_lens": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "optional_backends": optional,
    }
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embodied-lens",
        description="Portable visual ingress for Vision-Language-Action systems.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="Inspect runtime and optional backends.")
    doctor.set_defaults(handler=_doctor)

    demo = subparsers.add_parser("demo", help="Run a deterministic, hardware-free pipeline.")
    demo.add_argument("--frames", type=int, default=2)
    demo.add_argument("--cameras", type=int, default=2)
    demo.add_argument("--height", type=int, default=120)
    demo.add_argument("--width", type=int, default=160)
    demo.add_argument("--task", default="pick up the red cube")
    demo.add_argument("--realtime", action="store_true")
    demo.set_defaults(handler=_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "frames", 1) < 1 or getattr(args, "cameras", 1) < 1:
        parser.error("--frames and --cameras must be positive.")
    return int(args.handler(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
