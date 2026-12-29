"""The model I/O contract, written next to the ONNX file as ``emotion_model.json``.

The browser reads this file before it loads the model, so the label order, input
format and certainty thresholds live in exactly one place.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .labels import LABELS

CONTRACT_VERSION = 1

# A result is flagged "uncertain" when the top score is low OR the top two are close.
# These are display heuristics, not calibrated thresholds: the scores have not been
# calibrated, so they must not be read as probabilities.
DEFAULT_MIN_TOP_SCORE = 0.45
DEFAULT_MIN_MARGIN = 0.15


@dataclass(frozen=True)
class InputSpec:
    height: int = 48
    width: int = 48
    channels: int = 1
    layout: str = "NHWC"
    color: str = "grayscale"
    # Gray = 0.299 R + 0.587 G + 0.114 B (OpenCV's COLOR_BGR2GRAY), then x / 255.
    grayscale_weights: tuple[float, float, float] = (0.299, 0.587, 0.114)
    scale: float = 1.0 / 255.0
    offset: float = 0.0
    resize: str = "area"


@dataclass(frozen=True)
class Provenance:
    source: str = "emotion_model.h5 committed to the repository on 2025-08-31"
    training_data: str = "Not documented in the repository"
    license: str = "Not documented in the repository"
    evaluation: str = "No evaluation results are available"
    calibrated: bool = False
    verified: bool = False


@dataclass(frozen=True)
class ModelContract:
    labels: tuple[str, ...] = LABELS
    input: InputSpec = field(default_factory=InputSpec)
    output: str = "softmax"
    input_name: str = "input"
    output_name: str = "scores"
    min_top_score: float = DEFAULT_MIN_TOP_SCORE
    min_margin: float = DEFAULT_MIN_MARGIN
    provenance: Provenance = field(default_factory=Provenance)
    source_sha256: str = ""
    onnx_sha256: str = ""
    parameters: int = 0
    contract_version: int = CONTRACT_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def load_contract(path: Path) -> dict[str, Any]:
    """Load and sanity-check a contract file. Raises ValueError on a malformed file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if data.get("contract_version") != CONTRACT_VERSION:
        raise ValueError(f"{path}: unsupported contract_version {data.get('contract_version')!r}")
    labels = data.get("labels")
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        raise ValueError(f"{path}: 'labels' must be a non-empty list of strings")
    spec = data.get("input") or {}
    for key in ("height", "width", "channels"):
        if not isinstance(spec.get(key), int) or spec[key] <= 0:
            raise ValueError(f"{path}: input.{key} must be a positive integer")
    return data
