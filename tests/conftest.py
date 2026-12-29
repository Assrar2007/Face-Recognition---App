from __future__ import annotations

import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def converted_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A fresh conversion of the real model into a temp folder (never touches models/)."""
    from emotion_app.convert import convert

    h5 = MODELS / "emotion_model.h5"
    if not h5.is_file():
        pytest.skip("models/emotion_model.h5 is not present")
    out = tmp_path_factory.mktemp("converted")
    shutil.copy(h5, out / "emotion_model.h5")
    convert(out / "emotion_model.h5", out)
    return out


@pytest.fixture
def model_dir(converted_dir: Path, tmp_path: Path) -> Path:
    """A per-test writable copy of the converted model folder."""
    dest = tmp_path / "models"
    shutil.copytree(converted_dir, dest)
    return dest
