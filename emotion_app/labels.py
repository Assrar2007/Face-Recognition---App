"""Output label order for the bundled model.

The order below is the one hard-coded in the original ``main.py``. It is also the
standard FER-2013 class index order (0=Angry ... 6=Neutral). The repository does not
contain the training code or data, so this order could not be verified against the
training run itself. If you retrain, keep this tuple in the same order as your
training labels.
"""

from __future__ import annotations

LABELS: tuple[str, ...] = ("Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral")

NUM_CLASSES = len(LABELS)


def label_for_index(index: int) -> str:
    if not 0 <= index < NUM_CLASSES:
        raise IndexError(f"class index {index} out of range 0..{NUM_CLASSES - 1}")
    return LABELS[index]


def index_for_label(label: str) -> int:
    """Case-insensitive lookup, so dataset folders like ``happy/`` map correctly."""
    wanted = label.strip().lower()
    for i, name in enumerate(LABELS):
        if name.lower() == wanted:
            return i
    raise KeyError(f"unknown label {label!r}; expected one of {', '.join(LABELS)}")
