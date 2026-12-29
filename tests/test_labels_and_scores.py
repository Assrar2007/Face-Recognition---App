import numpy as np
import pytest

from emotion_app.contract import DEFAULT_MIN_MARGIN, DEFAULT_MIN_TOP_SCORE
from emotion_app.labels import LABELS, NUM_CLASSES, index_for_label, label_for_index
from emotion_app.postprocess import summarize, validate_scores


def test_label_order_matches_original_main_py():
    # The order hard-coded in the original main.py, which is also FER-2013 index order.
    assert LABELS == ("Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral")
    assert NUM_CLASSES == 7


def test_label_lookup_round_trip_and_case_insensitive():
    for i, name in enumerate(LABELS):
        assert label_for_index(i) == name
        assert index_for_label(name.upper()) == i
    assert index_for_label(" happy ") == 3
    with pytest.raises(KeyError):
        index_for_label("contempt")
    with pytest.raises(IndexError):
        label_for_index(7)


def onehot_ish(top: int, top_score: float, second: int | None = None, second_score: float = 0.0) -> np.ndarray:
    rest = 1.0 - top_score - second_score
    others = [i for i in range(7) if i not in (top, second)]
    v = np.full(7, rest / len(others))
    v[top] = top_score
    if second is not None:
        v[second] = second_score
    return v


def test_confident_result_is_not_flagged():
    s = summarize(onehot_ish(3, 0.9))
    assert s.label == "Happy" and s.index == 3
    assert s.top_score == pytest.approx(0.9)
    assert not s.uncertain
    assert sum(s.scores.values()) == pytest.approx(1.0)


def test_low_top_score_is_flagged():
    s = summarize(onehot_ish(6, DEFAULT_MIN_TOP_SCORE - 0.01))
    assert s.label == "Neutral" and s.uncertain


def test_close_runner_up_is_flagged_even_with_moderate_top():
    s = summarize(onehot_ish(4, 0.5, second=6, second_score=0.5 - DEFAULT_MIN_MARGIN + 0.01))
    assert s.label == "Sad" and s.runner_up == "Neutral"
    assert s.margin < DEFAULT_MIN_MARGIN and s.uncertain


def test_ties_break_to_lower_index_deterministically():
    s = summarize(np.full(7, 1 / 7))
    assert s.index == 0 and s.uncertain


@pytest.mark.parametrize(
    "bad,match",
    [
        (np.ones(6) / 6, "expected 7"),
        (np.array([np.nan] + [1 / 6] * 6), "NaN"),
        (np.array([-0.5, 1.5, 0, 0, 0, 0, 0]), "negative"),
        (np.ones(7), "sum"),
    ],
)
def test_invalid_scores_raise(bad, match):
    with pytest.raises(ValueError, match=match):
        validate_scores(bad)
