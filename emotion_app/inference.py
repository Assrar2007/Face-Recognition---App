"""Load the ONNX model + contract, validate them, and run batched inference.

Used by the server's startup check and by the evaluation CLI. The browser runs the
same ONNX file with ONNX Runtime Web.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .contract import load_contract
from .convert import sha256_file

log = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    """Raised with a human-readable reason and setup hint."""

    def __init__(self, reason: str, hint: str):
        super().__init__(reason)
        self.reason = reason
        self.hint = hint


SETUP_HINT = (
    "Place emotion_model.h5 in the models/ folder and run "
    "`python -m emotion_app.convert` to produce emotion_model.onnx and emotion_model.json."
)


@dataclass
class ClassifierInfo:
    onnx_path: Path
    contract: dict[str, Any]
    onnx_sha256: str


class ExpressionClassifier:
    def __init__(self, onnx_path: Path, contract_path: Path):
        self.onnx_path = Path(onnx_path)
        self.contract_path = Path(contract_path)
        self.contract = self._load_contract()
        self.labels: tuple[str, ...] = tuple(self.contract["labels"])
        spec = self.contract["input"]
        self.input_shape = (spec["height"], spec["width"], spec["channels"])
        self._session = self._load_session()
        self.self_test()

    def _load_contract(self) -> dict[str, Any]:
        if not self.contract_path.is_file():
            raise ModelUnavailable(f"{self.contract_path.name} was not found in the model folder", SETUP_HINT)
        try:
            return load_contract(self.contract_path)
        except ValueError as exc:
            raise ModelUnavailable(str(exc).replace(str(self.contract_path), self.contract_path.name), SETUP_HINT) from exc

    def _load_session(self) -> Any:
        import onnxruntime as ort

        if not self.onnx_path.is_file():
            raise ModelUnavailable(f"{self.onnx_path.name} was not found in the model folder", SETUP_HINT)
        expected = self.contract.get("onnx_sha256")
        if expected:
            actual = sha256_file(self.onnx_path)
            if actual != expected:
                raise ModelUnavailable(
                    "emotion_model.onnx does not match the checksum in emotion_model.json "
                    "(file changed or corrupt)",
                    SETUP_HINT,
                )
        try:
            sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        except Exception as exc:  # onnxruntime raises several exception types
            log.error("onnxruntime failed to load %s: %s", self.onnx_path, exc)
            raise ModelUnavailable(f"ONNX Runtime could not load {self.onnx_path.name} (see server log)", SETUP_HINT) from exc

        inputs, outputs = sess.get_inputs(), sess.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ModelUnavailable("model must have exactly one input and one output", SETUP_HINT)
        shape = inputs[0].shape
        if len(shape) != 4 or tuple(shape[1:]) != self.input_shape:
            raise ModelUnavailable(
                f"model input shape {shape} does not match contract {('batch', *self.input_shape)}", SETUP_HINT
            )
        out_shape = outputs[0].shape
        if len(out_shape) != 2 or out_shape[1] != len(self.labels):
            raise ModelUnavailable(
                f"model output shape {out_shape} does not match {len(self.labels)} labels", SETUP_HINT
            )
        self._input_name, self._output_name = inputs[0].name, outputs[0].name
        return sess

    def self_test(self) -> None:
        """Run a blank input through the model to catch broken weights early."""
        out = self.predict(np.zeros((1, *self.input_shape), dtype=np.float32))
        if not np.all(np.isfinite(out)) or not np.allclose(out.sum(axis=1), 1.0, atol=1e-3):
            raise ModelUnavailable("model self-test produced invalid scores (expected softmax output)", SETUP_HINT)

    def predict(self, batch: np.ndarray) -> np.ndarray:
        batch = np.asarray(batch, dtype=np.float32)
        if batch.ndim != 4 or batch.shape[1:] != self.input_shape:
            raise ValueError(f"expected batch of shape (N, {self.input_shape}), got {batch.shape}")
        if batch.shape[0] == 0:
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        return self._session.run([self._output_name], {self._input_name: batch})[0]
