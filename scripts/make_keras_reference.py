"""Regenerate tests/fixtures/keras_reference.npz with real Keras/TensorFlow.

TensorFlow is not a runtime dependency; it is only needed to refresh this fixture
after the model changes. Run with any Python that has TensorFlow installed:

    python scripts/make_keras_reference.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def probe_inputs() -> np.ndarray:
    rng = np.random.default_rng(1234)
    random = rng.random((5, 48, 48, 1), dtype=np.float32)
    zeros = np.zeros((1, 48, 48, 1), np.float32)
    mid = np.full((1, 48, 48, 1), 0.5, np.float32)
    ramp = np.tile(np.linspace(0, 1, 48, dtype=np.float32), (48, 1))[None, :, :, None]
    return np.concatenate([random, zeros, mid, ramp])


def main() -> None:
    import tensorflow as tf

    model = tf.keras.models.load_model(ROOT / "models" / "emotion_model.h5", compile=False)
    x = probe_inputs()
    y = model.predict(x, verbose=0)
    out = ROOT / "tests" / "fixtures" / "keras_reference.npz"
    np.savez_compressed(out, inputs=x, outputs=y, tf_version=np.array(tf.__version__))
    print(f"input {model.input_shape} output {model.output_shape}; wrote {out}")


if __name__ == "__main__":
    main()
