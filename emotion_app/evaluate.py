"""Evaluate the model on a labelled image dataset you supply.

No evaluation data ships with this repository, and the model's training data is
undocumented, so no metrics are reported anywhere in the app. Use this tool with
data you are licensed to use, ideally data the model was NOT trained on.

Dataset layout (one folder per label, case-insensitive; e.g. FER-2013's image export)::

    DATA/
      angry/  *.png|*.jpg
      happy/  ...
      ...

Images are assumed to be face crops already. Pass ``--detect`` for full photos;
faces are then found with OpenCV's Haar cascade (the detector the original main.py
used) and images with no face, or more than one, are counted and skipped.

Optional ``--groups groups.csv`` (columns ``path,group``, path relative to DATA)
breaks results down by condition, e.g. lighting, pose, glasses, or age band,
whatever annotations you have.

    python -m emotion_app.evaluate --data path/to/test --report report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import load_settings
from .inference import ExpressionClassifier, ModelUnavailable
from .labels import index_for_label
from .preprocess import make_batch, square_crop_box

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_metrics(cm: np.ndarray, labels: tuple[str, ...]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(labels):
        tp = cm[i, i]
        support = cm[i, :].sum()
        predicted = cm[:, i].sum()
        precision = tp / predicted if predicted else float("nan")
        recall = tp / support if support else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else float("nan")
        out[name] = {"precision": float(precision), "recall": float(recall), "f1": float(f1), "support": int(support)}
    return out


def expected_calibration_error(scores: np.ndarray, y_true: np.ndarray, bins: int = 10) -> float:
    """ECE over top-1 confidence. Large values mean the scores should not be read as probabilities."""
    if len(scores) == 0:
        return float("nan")
    conf = scores.max(axis=1)
    correct = (scores.argmax(axis=1) == y_true).astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def summarize_results(
    scores: np.ndarray, y_true: np.ndarray, labels: tuple[str, ...], min_top: float, min_margin: float
) -> dict[str, Any]:
    n = len(labels)
    if len(y_true) == 0:
        return {"samples": 0}
    y_pred = scores.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, n)
    per_class = per_class_metrics(cm, labels)
    sorted_scores = np.sort(scores, axis=1)
    margin = sorted_scores[:, -1] - sorted_scores[:, -2]
    uncertain = (sorted_scores[:, -1] < min_top) | (margin < min_margin)
    certain = ~uncertain
    f1s = [m["f1"] for m in per_class.values() if m["support"] > 0 and not np.isnan(m["f1"])]
    return {
        "samples": int(len(y_true)),
        "accuracy": float((y_pred == y_true).mean()),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "ece_top1": expected_calibration_error(scores, y_true),
        "flagged_uncertain_rate": float(uncertain.mean()),
        "accuracy_when_not_flagged": float((y_pred[certain] == y_true[certain]).mean()) if certain.any() else float("nan"),
        "accuracy_when_flagged": float((y_pred[uncertain] == y_true[uncertain]).mean()) if uncertain.any() else float("nan"),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(labels), "rows_true_cols_pred": cm.tolist()},
    }


def collect(data_dir: Path) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    for sub in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        try:
            idx = index_for_label(sub.name)
        except KeyError:
            print(f"skipping folder {sub.name!r}: not a known label", file=sys.stderr)
            continue
        items += [(p, idx) for p in sorted(sub.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
    return items


def load_face(path: Path, detect: bool, cascade: Any) -> np.ndarray | None | str:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return "unreadable"
    if not detect:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) != 1:
        return "no_face" if len(faces) == 0 else "multiple_faces"
    x, y, w, h = faces[0]
    box = square_crop_box(x, y, w, h, img.shape[1], img.shape[0], 1.0)
    return img[box.y : box.y + box.h, box.x : box.x + box.w] if box else "no_face"


def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = load_settings()
    clf = ExpressionClassifier(settings.onnx_path, settings.contract_path)
    labels = clf.labels
    items = collect(args.data)
    if args.limit:
        items = items[: args.limit]
    groups: dict[str, str] = {}
    if args.groups:
        with open(args.groups, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                groups[str(Path(row["path"]))] = row["group"]

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if args.detect else None
    skipped: Counter[str] = Counter()
    all_scores: list[np.ndarray] = []
    y_true: list[int] = []
    group_of: list[str] = []
    batch_faces: list[np.ndarray] = []
    batch_meta: list[tuple[int, str]] = []

    def flush() -> None:
        if batch_faces:
            all_scores.append(clf.predict(make_batch(batch_faces)))
            for label, group in batch_meta:
                y_true.append(label)
                group_of.append(group)
            batch_faces.clear()
            batch_meta.clear()

    for path, label in items:
        face = load_face(path, args.detect, cascade)
        if isinstance(face, str):
            skipped[face] += 1
            continue
        batch_faces.append(face)
        batch_meta.append((label, groups.get(str(path.relative_to(args.data)), "all")))
        if len(batch_faces) >= 256:
            flush()
    flush()

    scores = np.concatenate(all_scores) if all_scores else np.zeros((0, len(labels)), np.float32)
    yt = np.asarray(y_true, dtype=np.int64)
    min_top = clf.contract.get("min_top_score", 0.45)
    min_margin = clf.contract.get("min_margin", 0.15)
    report: dict[str, Any] = {
        "dataset": str(args.data),
        "face_detection": "haar" if args.detect else "pre-cropped",
        "skipped": dict(skipped),
        "class_counts": {labels[i]: int(c) for i, c in sorted(Counter(y_true).items())},
        "overall": summarize_results(scores, yt, labels, min_top, min_margin),
    }
    if args.groups:
        by_group: dict[str, list[int]] = defaultdict(list)
        for i, g in enumerate(group_of):
            by_group[g].append(i)
        report["by_group"] = {
            g: summarize_results(scores[idx], yt[idx], labels, min_top, min_margin) for g, idx in sorted(by_group.items())
        }
    return report


def print_report(report: dict[str, Any]) -> None:
    o = report["overall"]
    print(f"Dataset: {report['dataset']}  ({report['face_detection']})")
    if report["skipped"]:
        print(f"Skipped: {report['skipped']}")
    if not o.get("samples"):
        print("No samples evaluated.")
        return
    print(f"Samples: {o['samples']}  accuracy: {o['accuracy']:.3f}  macro-F1: {o['macro_f1']:.3f}  ECE: {o['ece_top1']:.3f}")
    print(
        f"Flagged uncertain: {o['flagged_uncertain_rate']:.1%}  "
        f"(accuracy not flagged {o['accuracy_when_not_flagged']:.3f} / flagged {o['accuracy_when_flagged']:.3f})"
    )
    print(f"{'class':<10}{'prec':>7}{'recall':>8}{'f1':>7}{'n':>7}")
    for name, m in o["per_class"].items():
        print(f"{name:<10}{m['precision']:>7.3f}{m['recall']:>8.3f}{m['f1']:>7.3f}{m['support']:>7}")
    for g, r in report.get("by_group", {}).items():
        if r.get("samples"):
            print(f"  group {g!r}: n={r['samples']} accuracy={r['accuracy']:.3f} macro-F1={r['macro_f1']:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with one sub-folder per label")
    parser.add_argument("--detect", action="store_true", help="detect faces with Haar cascade (for full photos)")
    parser.add_argument("--groups", type=Path, help="CSV with columns path,group for per-condition results")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N images")
    parser.add_argument("--report", type=Path, help="write the full report as JSON")
    args = parser.parse_args(argv)
    if not args.data.is_dir():
        print(f"--data {args.data} is not a directory", file=sys.stderr)
        return 2
    try:
        report = run(args)
    except ModelUnavailable as exc:
        print(f"Model unavailable: {exc.reason}\n{exc.hint}", file=sys.stderr)
        return 1
    print_report(report)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
