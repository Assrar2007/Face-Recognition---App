"""Convert the Keras ``emotion_model.h5`` into ONNX for the browser, without TensorFlow.

The bundled model is a plain Sequential CNN, so the converter reads the layer config
and weights straight from the HDF5 file with h5py and writes the ONNX graph with the
``onnx`` package. A NumPy reference forward pass (``reference_forward``) implements
the same maths independently, and the converted model is checked against it before
anything is written. ``tests/fixtures/keras_reference.npz`` also holds outputs from
real Keras so the tests can check all three agree.

Supported layers: InputLayer, Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
Activation (relu, softmax, linear). Anything else raises ``UnsupportedModelError``;
convert such models with tf2onnx instead and write the contract file by hand.

Usage::

    python -m emotion_app.convert                       # models/emotion_model.h5 -> .onnx + .json
    python -m emotion_app.convert --inspect             # print the architecture only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .contract import InputSpec, ModelContract
from .labels import LABELS

log = logging.getLogger(__name__)

OPSET = 17
IR_VERSION = 8


class ModelFileError(RuntimeError):
    """The model file is missing, unreadable or corrupt."""


class UnsupportedModelError(RuntimeError):
    """The model uses layers or settings this converter does not handle."""


@dataclass
class Layer:
    kind: str
    name: str
    config: dict[str, Any]
    weights: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class KerasModel:
    input_shape: tuple[int, int, int]  # H, W, C
    layers: list[Layer]
    keras_version: str

    @property
    def parameters(self) -> int:
        return int(sum(w.size for layer in self.layers for w in layer.weights.values()))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- reading


def _find_weight(group: Any, suffix: str) -> np.ndarray | None:
    found: list[np.ndarray] = []

    def visit(name: str, obj: Any) -> None:
        leaf = name.rsplit("/", 1)[-1]
        if hasattr(obj, "shape") and (leaf == suffix or leaf == f"{suffix}:0"):
            found.append(np.asarray(obj[()], dtype=np.float32))

    group.visititems(visit)
    if len(found) > 1:
        raise UnsupportedModelError(f"ambiguous weights '{suffix}' in group {group.name}")
    return found[0] if found else None


def read_keras_h5(path: Path) -> KerasModel:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise ModelFileError("h5py is required to read .h5 models: pip install h5py") from exc

    path = Path(path)
    if not path.is_file():
        raise ModelFileError(f"model file not found: {path}")
    try:
        fh = h5py.File(path, "r")
    except OSError as exc:
        raise ModelFileError(f"{path} is not a readable HDF5 file (corrupt or incomplete download?): {exc}") from exc

    with fh:
        raw = fh.attrs.get("model_config")
        if raw is None:
            raise ModelFileError(f"{path} has no 'model_config'; it may be a weights-only file")
        config = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
        keras_version = fh.attrs.get("keras_version", "unknown")
        keras_version = keras_version if isinstance(keras_version, str) else keras_version.decode()
        if config.get("class_name") != "Sequential":
            raise UnsupportedModelError(f"only Sequential models are supported, got {config.get('class_name')}")
        if "model_weights" not in fh:
            raise ModelFileError(f"{path} has no 'model_weights' group")
        weights_root = fh["model_weights"]

        layer_cfgs = config["config"]["layers"]
        input_shape: tuple[int, int, int] | None = None
        batch_shape = config["config"].get("build_input_shape")
        layers: list[Layer] = []
        for cfg in layer_cfgs:
            kind, lc = cfg["class_name"], cfg["config"]
            if kind == "InputLayer":
                batch_shape = lc.get("batch_shape") or lc.get("batch_input_shape") or batch_shape
                continue
            if lc.get("batch_input_shape"):
                batch_shape = lc["batch_input_shape"]
            layer = Layer(kind=kind, name=lc["name"], config=lc)
            if kind in ("Conv2D", "Dense"):
                if lc["name"] not in weights_root:
                    raise ModelFileError(f"weights for layer '{lc['name']}' are missing")
                group = weights_root[lc["name"]]
                kernel = _find_weight(group, "kernel")
                if kernel is None:
                    raise ModelFileError(f"kernel for layer '{lc['name']}' is missing")
                layer.weights["kernel"] = kernel
                if lc.get("use_bias", True):
                    bias = _find_weight(group, "bias")
                    if bias is None:
                        raise ModelFileError(f"bias for layer '{lc['name']}' is missing")
                    layer.weights["bias"] = bias
            layers.append(layer)

        if not batch_shape or len(batch_shape) != 4:
            raise UnsupportedModelError(f"expected a 4-D image input (N, H, W, C), got {batch_shape}")
        input_shape = (int(batch_shape[1]), int(batch_shape[2]), int(batch_shape[3]))

    model = KerasModel(input_shape=input_shape, layers=layers, keras_version=keras_version)
    _check_supported(model)
    return model


_ACTIVATIONS = {"relu", "softmax", "linear"}


def _check_supported(model: KerasModel) -> None:
    for layer in model.layers:
        c = layer.config
        if layer.kind not in {"Conv2D", "MaxPooling2D", "Flatten", "Dense", "Dropout", "Activation"}:
            raise UnsupportedModelError(f"layer type {layer.kind} ({layer.name}) is not supported")
        if c.get("data_format", "channels_last") != "channels_last":
            raise UnsupportedModelError(f"{layer.name}: only channels_last is supported")
        act = c.get("activation")
        if act is not None and act not in _ACTIVATIONS:
            raise UnsupportedModelError(f"{layer.name}: activation {act!r} is not supported")
        if layer.kind == "Conv2D":
            if tuple(c.get("dilation_rate", (1, 1))) != (1, 1) or c.get("groups", 1) != 1:
                raise UnsupportedModelError(f"{layer.name}: dilated or grouped convolutions are not supported")
            if c.get("padding") not in ("valid", "same"):
                raise UnsupportedModelError(f"{layer.name}: padding {c.get('padding')!r} is not supported")
        if layer.kind == "MaxPooling2D" and c.get("padding", "valid") != "valid":
            raise UnsupportedModelError(f"{layer.name}: only 'valid' max pooling is supported")


# --------------------------------------------------------------------------- numpy reference


def _same_pads(size: int, k: int, s: int) -> tuple[int, int]:
    out = math.ceil(size / s)
    total = max((out - 1) * s + k - size, 0)
    return total // 2, total - total // 2


def _activate(x: np.ndarray, act: str | None) -> np.ndarray:
    if act in (None, "linear"):
        return x
    if act == "relu":
        return np.maximum(x, 0)
    if act == "softmax":
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    raise UnsupportedModelError(act)


def reference_forward(model: KerasModel, x: np.ndarray) -> np.ndarray:
    """Plain NumPy forward pass in NHWC, independent of the ONNX graph."""
    x = np.asarray(x, dtype=np.float64)
    for layer in model.layers:
        c = layer.config
        if layer.kind == "Conv2D":
            k = layer.weights["kernel"].astype(np.float64)  # kh, kw, cin, cout
            kh, kw, _, cout = k.shape
            sh, sw = c.get("strides", (1, 1))
            if c["padding"] == "same":
                pt, pb = _same_pads(x.shape[1], kh, sh)
                pl, pr = _same_pads(x.shape[2], kw, sw)
                x = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)))
            n, h, w, _ = x.shape
            oh, ow = (h - kh) // sh + 1, (w - kw) // sw + 1
            out = np.zeros((n, oh, ow, cout))
            for i in range(kh):
                for j in range(kw):
                    patch = x[:, i : i + sh * oh : sh, j : j + sw * ow : sw, :]
                    out += patch @ k[i, j]
            if "bias" in layer.weights:
                out += layer.weights["bias"]
            x = _activate(out, c.get("activation"))
        elif layer.kind == "MaxPooling2D":
            ph, pw = c.get("pool_size", (2, 2))
            sh, sw = c.get("strides") or (ph, pw)
            n, h, w, ch = x.shape
            oh, ow = (h - ph) // sh + 1, (w - pw) // sw + 1
            out = np.full((n, oh, ow, ch), -np.inf)
            for i in range(ph):
                for j in range(pw):
                    out = np.maximum(out, x[:, i : i + sh * oh : sh, j : j + sw * ow : sw, :])
            x = out
        elif layer.kind == "Flatten":
            x = x.reshape(x.shape[0], -1)
        elif layer.kind == "Dense":
            x = x @ layer.weights["kernel"].astype(np.float64)
            if "bias" in layer.weights:
                x = x + layer.weights["bias"]
            x = _activate(x, c.get("activation"))
        elif layer.kind == "Activation":
            x = _activate(x, c.get("activation"))
        # Dropout is the identity at inference time.
    return x.astype(np.float32)


# --------------------------------------------------------------------------- onnx export


def to_onnx(model: KerasModel, input_name: str = "input", output_name: str = "scores") -> Any:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes: list[Any] = []
    inits: list[Any] = []
    counter = 0

    def fresh(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}_{counter}"

    def add_activation(x: str, act: str | None) -> str:
        if act in (None, "linear"):
            return x
        out = fresh(act)
        if act == "relu":
            nodes.append(helper.make_node("Relu", [x], [out]))
        else:
            nodes.append(helper.make_node("Softmax", [x], [out], axis=-1))
        return out

    h, w, c = model.input_shape
    cur = fresh("nchw")
    nodes.append(helper.make_node("Transpose", [input_name], [cur], perm=[0, 3, 1, 2]))
    layout = "NCHW"
    spatial = (h, w)

    for layer in model.layers:
        cfg = layer.config
        if layer.kind == "Conv2D":
            k = layer.weights["kernel"]  # kh, kw, cin, cout
            kh, kw = k.shape[:2]
            sh, sw = cfg.get("strides", (1, 1))
            if cfg["padding"] == "same":
                pt, pb = _same_pads(spatial[0], kh, sh)
                pl, pr = _same_pads(spatial[1], kw, sw)
                pads = [pt, pl, pb, pr]
            else:
                pads = [0, 0, 0, 0]
            wname, bname = f"{layer.name}_W", f"{layer.name}_B"
            inits.append(numpy_helper.from_array(np.ascontiguousarray(k.transpose(3, 2, 0, 1)), wname))
            ins = [cur, wname]
            if "bias" in layer.weights:
                inits.append(numpy_helper.from_array(layer.weights["bias"], bname))
                ins.append(bname)
            out = fresh(layer.name)
            nodes.append(helper.make_node("Conv", ins, [out], kernel_shape=[kh, kw], strides=[sh, sw], pads=pads))
            cur = add_activation(out, cfg.get("activation"))
            ph_total, pw_total = pads[0] + pads[2], pads[1] + pads[3]
            spatial = ((spatial[0] + ph_total - kh) // sh + 1, (spatial[1] + pw_total - kw) // sw + 1)
        elif layer.kind == "MaxPooling2D":
            ph, pw = cfg.get("pool_size", (2, 2))
            sh, sw = cfg.get("strides") or (ph, pw)
            out = fresh(layer.name)
            nodes.append(helper.make_node("MaxPool", [cur], [out], kernel_shape=[ph, pw], strides=[sh, sw]))
            cur = out
            spatial = ((spatial[0] - ph) // sh + 1, (spatial[1] - pw) // sw + 1)
        elif layer.kind == "Flatten":
            if layout == "NCHW":
                # Keras flattens in NHWC order, so go back to NHWC first.
                nhwc = fresh("nhwc")
                nodes.append(helper.make_node("Transpose", [cur], [nhwc], perm=[0, 2, 3, 1]))
                cur = nhwc
                layout = "flat"
            out = fresh(layer.name)
            nodes.append(helper.make_node("Flatten", [cur], [out], axis=1))
            cur = out
        elif layer.kind == "Dense":
            if layout == "NCHW":
                raise UnsupportedModelError(f"{layer.name}: Dense on a 4-D tensor needs a Flatten first")
            wname, bname = f"{layer.name}_W", f"{layer.name}_B"
            inits.append(numpy_helper.from_array(layer.weights["kernel"], wname))
            mm = fresh(layer.name)
            nodes.append(helper.make_node("MatMul", [cur, wname], [mm]))
            cur = mm
            if "bias" in layer.weights:
                inits.append(numpy_helper.from_array(layer.weights["bias"], bname))
                added = fresh(f"{layer.name}_bias")
                nodes.append(helper.make_node("Add", [cur, bname], [added]))
                cur = added
            cur = add_activation(cur, cfg.get("activation"))
        elif layer.kind == "Activation":
            cur = add_activation(cur, cfg.get("activation"))
        elif layer.kind == "Dropout":
            continue

    nodes.append(helper.make_node("Identity", [cur], [output_name]))
    num_out = model.layers[-1].weights["kernel"].shape[1] if model.layers[-1].kind == "Dense" else None
    graph = helper.make_graph(
        nodes,
        "expression_classifier",
        [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, ["batch", h, w, c])],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, ["batch", num_out])],
        initializer=inits,
    )
    onnx_model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="emotion_app.convert",
        doc_string="Converted from emotion_model.h5. Outputs softmax scores (uncalibrated).",
    )
    onnx_model.ir_version = IR_VERSION
    onnx.checker.check_model(onnx_model, full_check=True)
    return onnx_model


# --------------------------------------------------------------------------- driver


def convert(h5_path: Path, out_dir: Path, *, atol: float = 1e-4, seed: int = 0) -> ModelContract:
    """Convert, verify against the NumPy reference, and write .onnx + .json atomically."""
    import onnx
    import onnxruntime as ort

    model = read_keras_h5(h5_path)
    h, w, c = model.input_shape
    last = model.layers[-1]
    num_out = last.weights["kernel"].shape[1] if last.kind == "Dense" else -1
    if num_out != len(LABELS):
        raise UnsupportedModelError(f"model has {num_out} outputs but {len(LABELS)} labels are defined")
    if c != 1:
        raise UnsupportedModelError(f"expected a single grayscale channel, model takes {c}")
    if last.config.get("activation") != "softmax":
        raise UnsupportedModelError("the final layer must end in softmax")

    onnx_model = to_onnx(model)
    payload = onnx_model.SerializeToString()

    sess = ort.InferenceSession(payload, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    probe = rng.random((8, h, w, c), dtype=np.float32)
    got = sess.run(None, {"input": probe})[0]
    want = reference_forward(model, probe)
    diff = float(np.max(np.abs(got - want)))
    if diff > atol:
        raise RuntimeError(f"ONNX output differs from the NumPy reference by {diff:.2e} (> {atol})")
    if not np.allclose(got.sum(axis=1), 1.0, atol=1e-4):
        raise RuntimeError("ONNX output rows do not sum to 1")
    log.info("verified ONNX against NumPy reference: max |diff| = %.2e", diff)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(h5_path).stem
    onnx_path = out_dir / f"{stem}.onnx"
    json_path = out_dir / f"{stem}.json"
    tmp = onnx_path.with_suffix(".onnx.tmp")
    tmp.write_bytes(payload)
    onnx.checker.check_model(str(tmp))
    tmp.replace(onnx_path)

    contract = ModelContract(
        input=replace(InputSpec(), height=h, width=w, channels=c),
        source_sha256=sha256_file(Path(h5_path)),
        onnx_sha256=sha256_file(onnx_path),
        parameters=model.parameters,
    )
    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(contract.to_json(), encoding="utf-8")
    tmp_json.replace(json_path)
    return contract


def describe(model: KerasModel) -> str:
    lines = [f"Keras version: {model.keras_version}", f"Input (H, W, C): {model.input_shape}"]
    for layer in model.layers:
        shapes = ", ".join(f"{k}{tuple(v.shape)}" for k, v in layer.weights.items())
        act = layer.config.get("activation")
        lines.append(f"  {layer.kind:<13} {layer.name:<16} {('act=' + act) if act else '':<14} {shapes}")
    lines.append(f"Parameters: {model.parameters:,}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--h5", type=Path, default=root / "models" / "emotion_model.h5")
    parser.add_argument("--out", type=Path, default=root / "models")
    parser.add_argument("--inspect", action="store_true", help="print the architecture and exit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.inspect:
            print(describe(read_keras_h5(args.h5)))
            return 0
        contract = convert(args.h5, args.out)
    except (ModelFileError, UnsupportedModelError, RuntimeError) as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.out / (args.h5.stem + '.onnx')} ({contract.parameters:,} parameters)")
    print(f"Wrote {args.out / (args.h5.stem + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
