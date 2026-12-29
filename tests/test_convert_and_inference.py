import json
from pathlib import Path

import numpy as np
import pytest

from conftest import FIXTURES, MODELS
from emotion_app.contract import load_contract
from emotion_app.convert import ModelFileError, UnsupportedModelError, read_keras_h5, reference_forward
from emotion_app.inference import ExpressionClassifier, ModelUnavailable
from emotion_app.labels import LABELS

H5 = MODELS / "emotion_model.h5"
needs_h5 = pytest.mark.skipif(not H5.is_file(), reason="models/emotion_model.h5 not present")


@needs_h5
def test_h5_architecture_matches_expected_contract():
    m = read_keras_h5(H5)
    assert m.input_shape == (48, 48, 1)
    assert m.layers[-1].kind == "Dense" and m.layers[-1].config["activation"] == "softmax"
    assert m.layers[-1].weights["kernel"].shape == (2048 // 16, len(LABELS))
    assert m.parameters == 355_847


@needs_h5
def test_numpy_reference_matches_real_keras_outputs():
    ref = np.load(FIXTURES / "keras_reference.npz")
    got = reference_forward(read_keras_h5(H5), ref["inputs"])
    np.testing.assert_allclose(got, ref["outputs"], atol=1e-5)


def test_onnx_matches_real_keras_outputs(model_dir: Path):
    ref = np.load(FIXTURES / "keras_reference.npz")
    clf = ExpressionClassifier(model_dir / "emotion_model.onnx", model_dir / "emotion_model.json")
    np.testing.assert_allclose(clf.predict(ref["inputs"]), ref["outputs"], atol=1e-5)


def test_contract_written_by_converter(model_dir: Path):
    c = load_contract(model_dir / "emotion_model.json")
    assert c["labels"] == list(LABELS)
    assert c["input"]["height"] == 48 and c["input"]["channels"] == 1 and c["input"]["layout"] == "NHWC"
    assert c["input"]["scale"] == pytest.approx(1 / 255)
    assert c["provenance"]["calibrated"] is False and c["provenance"]["verified"] is False
    assert len(c["onnx_sha256"]) == 64


def test_classifier_batch_and_shape_validation(model_dir: Path):
    clf = ExpressionClassifier(model_dir / "emotion_model.onnx", model_dir / "emotion_model.json")
    out = clf.predict(np.random.default_rng(0).random((3, 48, 48, 1), dtype=np.float32))
    assert out.shape == (3, 7)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-5)
    assert clf.predict(np.zeros((0, 48, 48, 1), np.float32)).shape == (0, 7)
    with pytest.raises(ValueError):
        clf.predict(np.zeros((1, 48, 48, 3), np.float32))


def test_missing_onnx_gives_setup_hint(model_dir: Path):
    (model_dir / "emotion_model.onnx").unlink()
    with pytest.raises(ModelUnavailable) as exc:
        ExpressionClassifier(model_dir / "emotion_model.onnx", model_dir / "emotion_model.json")
    assert "was not found" in exc.value.reason and "emotion_app.convert" in exc.value.hint


def test_corrupt_onnx_is_detected_by_checksum(model_dir: Path):
    p = model_dir / "emotion_model.onnx"
    data = bytearray(p.read_bytes())
    data[len(data) // 2] ^= 0xFF
    p.write_bytes(bytes(data))
    with pytest.raises(ModelUnavailable, match="checksum"):
        ExpressionClassifier(p, model_dir / "emotion_model.json")


def test_garbage_onnx_without_checksum_fails_cleanly(model_dir: Path):
    contract = json.loads((model_dir / "emotion_model.json").read_text())
    contract["onnx_sha256"] = ""
    (model_dir / "emotion_model.json").write_text(json.dumps(contract))
    (model_dir / "emotion_model.onnx").write_bytes(b"not an onnx file")
    with pytest.raises(ModelUnavailable, match="could not load"):
        ExpressionClassifier(model_dir / "emotion_model.onnx", model_dir / "emotion_model.json")


def test_label_count_mismatch_is_rejected(model_dir: Path):
    contract = json.loads((model_dir / "emotion_model.json").read_text())
    contract["labels"] = contract["labels"][:6]
    (model_dir / "emotion_model.json").write_text(json.dumps(contract))
    with pytest.raises(ModelUnavailable, match="output shape"):
        ExpressionClassifier(model_dir / "emotion_model.onnx", model_dir / "emotion_model.json")


def test_malformed_contract_is_rejected(model_dir: Path):
    (model_dir / "emotion_model.json").write_text("{not json")
    with pytest.raises(ModelUnavailable, match="not valid JSON"):
        ExpressionClassifier(model_dir / "emotion_model.onnx", model_dir / "emotion_model.json")


def test_corrupt_h5_raises_model_file_error(tmp_path: Path):
    bad = tmp_path / "emotion_model.h5"
    bad.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 100)
    with pytest.raises(ModelFileError, match="not a readable HDF5"):
        read_keras_h5(bad)
    with pytest.raises(ModelFileError, match="not found"):
        read_keras_h5(tmp_path / "missing.h5")


def test_unsupported_layer_is_reported(tmp_path: Path):
    h5py = pytest.importorskip("h5py")
    cfg = {
        "class_name": "Sequential",
        "config": {
            "layers": [
                {"class_name": "InputLayer", "config": {"batch_shape": [None, 48, 48, 1], "name": "in"}},
                {"class_name": "BatchNormalization", "config": {"name": "bn"}},
            ]
        },
    }
    p = tmp_path / "m.h5"
    with h5py.File(p, "w") as f:
        f.attrs["model_config"] = json.dumps(cfg)
        f.create_group("model_weights")
    with pytest.raises(UnsupportedModelError, match="BatchNormalization"):
        read_keras_h5(p)
