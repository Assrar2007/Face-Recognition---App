from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pytest

from emotion_app import evaluate
from emotion_app.evaluate import confusion_matrix, expected_calibration_error, per_class_metrics, summarize_results

LABELS3 = ("A", "B", "C")


def test_confusion_matrix_and_per_class_metrics():
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 0])
    cm = confusion_matrix(y_true, y_pred, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    m = per_class_metrics(cm, LABELS3)
    assert m["A"]["precision"] == pytest.approx(0.5) and m["A"]["recall"] == pytest.approx(0.5)
    assert m["B"]["precision"] == pytest.approx(2 / 3) and m["B"]["recall"] == pytest.approx(1.0)
    assert m["C"]["support"] == 1 and m["C"]["recall"] == 0


def test_ece_is_zero_for_perfectly_calibrated_and_large_for_overconfident():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(perfect, y) == pytest.approx(0.0)
    overconfident = np.array([[0.99, 0.01]] * 4)  # always says class 0 at 99%, right half the time
    assert expected_calibration_error(overconfident, y) == pytest.approx(0.49)


def test_summary_reports_uncertain_split():
    scores = np.array([[0.9, 0.05, 0.05], [0.4, 0.35, 0.25], [0.1, 0.8, 0.1]])
    s = summarize_results(scores, np.array([0, 1, 1]), LABELS3, 0.45, 0.15)
    assert s["samples"] == 3 and s["accuracy"] == pytest.approx(2 / 3)
    assert s["flagged_uncertain_rate"] == pytest.approx(1 / 3)
    assert s["accuracy_when_not_flagged"] == pytest.approx(1.0)
    assert s["accuracy_when_flagged"] == pytest.approx(0.0)


def test_cli_runs_end_to_end_on_a_tiny_synthetic_folder(model_dir: Path, tmp_path: Path, monkeypatch):
    """Exercises the pipeline only; synthetic images say nothing about model quality."""
    monkeypatch.setenv("EXPRESSION_MODEL_DIR", str(model_dir))
    data = tmp_path / "data"
    rng = np.random.default_rng(0)
    for label in ("happy", "Sad", "unknown_label"):
        (data / label).mkdir(parents=True)
        for i in range(3):
            cv2.imwrite(str(data / label / f"{i}.png"), rng.integers(0, 256, (48, 48), dtype=np.uint8))
    (data / "happy" / "broken.png").write_bytes(b"nope")
    groups = tmp_path / "groups.csv"
    groups.write_text("path,group\nhappy/0.png,dim\nSad/0.png,dim\n")

    report = evaluate.run(Namespace(data=data, detect=False, groups=groups, limit=0))
    assert report["overall"]["samples"] == 6
    assert report["skipped"] == {"unreadable": 1}
    assert report["class_counts"] == {"Happy": 3, "Sad": 3}
    assert set(report["by_group"]) == {"all", "dim"} and report["by_group"]["dim"]["samples"] == 2
