"""Write the shared preprocessing fixture used by the TypeScript tests.

The browser re-implements grayscale conversion and INTER_AREA resizing. This
fixture records what OpenCV (the reference pipeline) produces for a few RGBA
crops, so ``web/src/core/preprocess.test.ts`` can check the two agree.

    python scripts/make_preprocess_fixture.py
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from emotion_app.preprocess import to_model_input  # noqa: E402


def make_rgba(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack(
        [
            (xx * 255 / max(w - 1, 1)),
            (yy * 255 / max(h - 1, 1)),
            ((xx + yy) % 64) * 4,
        ],
        axis=-1,
    )
    noise = rng.integers(-40, 40, size=(h, w, 3))
    rgb = np.clip(base + noise, 0, 255).astype(np.uint8)
    alpha = np.full((h, w, 1), 255, np.uint8)
    return np.concatenate([rgb, alpha], axis=-1)


def main() -> None:
    cases = []
    for h, w, seed in [(96, 96, 1), (97, 61, 2), (48, 48, 3), (121, 88, 4)]:
        rgba = make_rgba(h, w, seed)
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        expected = to_model_input(bgr)[:, :, 0]
        cases.append(
            {
                "width": w,
                "height": h,
                "rgba_b64": base64.b64encode(rgba.tobytes()).decode(),
                "gray_b64": base64.b64encode(gray.tobytes()).decode(),
                "expected_b64": base64.b64encode(expected.astype(np.float32).tobytes()).decode(),
            }
        )
    out = ROOT / "web" / "src" / "core" / "__fixtures__" / "preprocess.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"opencv": cv2.__version__, "cases": cases}), encoding="utf-8")
    print(f"wrote {out} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
