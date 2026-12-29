"""Reference preprocessing. The browser implementation in ``web/src/core/preprocess.ts``
mirrors this file, and a shared fixture (``web/src/core/__fixtures__``) checks both agree.

Pipeline used by the original ``main.py`` (and assumed to match training):
  BGR frame -> grayscale (OpenCV weights) -> face crop -> resize to 48x48 with
  INTER_AREA -> float32 / 255 -> shape (48, 48, 1)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .contract import InputSpec

MIN_FACE_PX = 32  # below this the crop would be upsampled heavily; results get unreliable


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int


def square_crop_box(x: float, y: float, w: float, h: float, img_w: int, img_h: int, scale: float = 1.0) -> Box | None:
    """Square box centred on a detection, side = max(w, h) * scale, clamped to the image.

    Returns None when the clamped box is empty. Clamping can make the box
    non-square at the image edge; the resize step then stretches it slightly,
    the same thing the original Haar pipeline would do with an edge face.
    """
    if img_w <= 0 or img_h <= 0 or w <= 0 or h <= 0 or scale <= 0:
        return None
    side = max(w, h) * scale
    cx, cy = x + w / 2.0, y + h / 2.0
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x1 = int(round(cx + side / 2.0))
    y1 = int(round(cy + side / 2.0))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img_w, x1), min(img_h, y1)
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    return Box(x0, y0, x1 - x0, y1 - y0)


def to_gray(image: np.ndarray) -> np.ndarray:
    """uint8 BGR / BGRA / gray -> uint8 gray using OpenCV's BT.601 weights."""
    if image.dtype != np.uint8:
        raise TypeError(f"expected uint8 image, got {image.dtype}")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"unsupported image shape {image.shape}")


def to_model_input(face: np.ndarray, spec: InputSpec | None = None) -> np.ndarray:
    """One face crop (any size, uint8 BGR or gray) -> float32 array (H, W, 1)."""
    spec = spec or InputSpec()
    gray = to_gray(face)
    if gray.shape[0] == 0 or gray.shape[1] == 0:
        raise ValueError("empty face crop")
    resized = cv2.resize(gray, (spec.width, spec.height), interpolation=cv2.INTER_AREA)
    out = resized.astype(np.float32) * np.float32(spec.scale) + np.float32(spec.offset)
    return out[:, :, np.newaxis]


def make_batch(faces: list[np.ndarray], spec: InputSpec | None = None) -> np.ndarray:
    spec = spec or InputSpec()
    if not faces:
        return np.zeros((0, spec.height, spec.width, spec.channels), dtype=np.float32)
    return np.stack([to_model_input(f, spec) for f in faces]).astype(np.float32)
