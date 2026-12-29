"""Turn a raw score vector into what the UI shows. Mirrored in ``web/src/core/scores.ts``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contract import DEFAULT_MIN_MARGIN, DEFAULT_MIN_TOP_SCORE
from .labels import LABELS


@dataclass(frozen=True)
class ScoreSummary:
    label: str
    index: int
    top_score: float
    runner_up: str
    margin: float
    uncertain: bool
    scores: dict[str, float]


def validate_scores(scores: np.ndarray, num_classes: int = len(LABELS), tol: float = 1e-3) -> np.ndarray:
    """Check a softmax output vector and return it as float64.

    Raises ValueError for the wrong length, non-finite values, negatives, or a
    sum far from 1 (which would mean the model is not ending in softmax, or the
    output was mangled).
    """
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.shape[0] != num_classes:
        raise ValueError(f"expected {num_classes} scores, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores contain NaN or infinity")
    if np.any(arr < -tol):
        raise ValueError("scores contain negative values")
    total = float(arr.sum())
    if abs(total - 1.0) > max(tol, 1e-2):
        raise ValueError(f"scores sum to {total:.4f}, expected 1 (softmax output)")
    return np.clip(arr, 0.0, 1.0)


def summarize(
    scores: np.ndarray,
    labels: tuple[str, ...] = LABELS,
    min_top_score: float = DEFAULT_MIN_TOP_SCORE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> ScoreSummary:
    arr = validate_scores(scores, len(labels))
    order = np.argsort(-arr, kind="stable")
    top, second = int(order[0]), int(order[1])
    margin = float(arr[top] - arr[second])
    uncertain = bool(arr[top] < min_top_score or margin < min_margin)
    return ScoreSummary(
        label=labels[top],
        index=top,
        top_score=float(arr[top]),
        runner_up=labels[second],
        margin=margin,
        uncertain=uncertain,
        scores={name: float(v) for name, v in zip(labels, arr)},
    )
