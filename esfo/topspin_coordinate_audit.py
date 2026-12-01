"""Platform and native binary identity for the read-only Eq. (4) audit."""

from __future__ import annotations

from pathlib import Path
import platform

from .colmap import OPENCV_VERSION
from .provenance import file_sha256


def opencv_coordinate_runtime_identity() -> dict[str, str]:
    import cv2

    # The pinned wheel exposes its imported binary, not just its Python
    # bootstrap, as _native. A directly imported extension is also unambiguous.
    extension = getattr(getattr(cv2, "_native", cv2), "__file__", None)
    if (cv2.__version__ != OPENCV_VERSION or not isinstance(extension, str)
            or Path(extension).suffix.lower() not in {".so", ".pyd", ".dylib"}):
        raise ValueError("cannot identify the pinned OpenCV extension for the Eq. (4) audit")
    return {
        "schema": "esfo-opencv-coordinate-runtime-v1",
        "opencv_version": cv2.__version__,
        "native_sha256": file_sha256(extension),
        "system": platform.system(),
        "machine": platform.machine(),
    }
