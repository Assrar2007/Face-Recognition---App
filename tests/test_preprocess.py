import cv2
import numpy as np
import pytest

from emotion_app.preprocess import Box, make_batch, square_crop_box, to_gray, to_model_input


def test_square_crop_is_centred_and_scaled():
    box = square_crop_box(100, 100, 60, 80, 640, 480, scale=1.0)
    assert box == Box(90, 100, 80, 80)
    bigger = square_crop_box(100, 100, 60, 80, 640, 480, scale=1.5)
    assert bigger.w == bigger.h == 120
    # centre is preserved
    assert bigger.x + bigger.w / 2 == pytest.approx(130) and bigger.y + bigger.h / 2 == pytest.approx(140)


def test_square_crop_clamps_to_image_edges():
    box = square_crop_box(-20, -10, 100, 100, 200, 150, scale=1.2)
    assert box.x == 0 and box.y == 0
    assert box.x + box.w <= 200 and box.y + box.h <= 150


@pytest.mark.parametrize("args", [(0, 0, 0, 10, 100, 100), (0, 0, 10, 10, 0, 100), (500, 500, 10, 10, 100, 100)])
def test_square_crop_rejects_degenerate_input(args):
    assert square_crop_box(*args) is None


def test_gray_uses_opencv_bt601_weights():
    bgr = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)  # pure B, G, R
    gray = to_gray(bgr)
    assert gray.tolist() == [[29, 150, 76]]  # round(255 * 0.114 / 0.587 / 0.299)


def test_gray_accepts_gray_and_bgra_and_rejects_float():
    g = np.full((4, 4), 7, np.uint8)
    assert to_gray(g) is g
    bgra = np.zeros((4, 4, 4), np.uint8)
    assert to_gray(bgra).shape == (4, 4)
    with pytest.raises(TypeError):
        to_gray(g.astype(np.float32))


def test_model_input_shape_range_and_dtype():
    face = np.random.default_rng(0).integers(0, 256, (120, 97, 3), dtype=np.uint8)
    x = to_model_input(face)
    assert x.shape == (48, 48, 1) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_model_input_matches_original_main_py_pipeline():
    face = np.random.default_rng(1).integers(0, 256, (150, 150, 3), dtype=np.uint8)
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    legacy = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA).astype("float32") / 255.0
    np.testing.assert_allclose(to_model_input(face)[:, :, 0], legacy, atol=1e-7)


def test_batch_stacks_and_handles_empty():
    faces = [np.zeros((60, 60, 3), np.uint8), np.full((90, 70), 255, np.uint8)]
    b = make_batch(faces)
    assert b.shape == (2, 48, 48, 1)
    assert b[1].min() == pytest.approx(1.0)
    assert make_batch([]).shape == (0, 48, 48, 1)
