"""Built-in visual sources."""

from embodied_lens.sources.base import CameraSource
from embodied_lens.sources.images import ImageFolderSource
from embodied_lens.sources.opencv import OpenCVCamera
from embodied_lens.sources.synthetic import SyntheticCamera

__all__ = ["CameraSource", "ImageFolderSource", "OpenCVCamera", "SyntheticCamera"]
