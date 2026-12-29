from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from emotion_app.config import load_settings
from emotion_app.server import create_app


def settings_for(model_dir: Path, web_dist: Path, auto_convert: bool = False):
    return replace(load_settings({}), model_dir=model_dir, web_dist=web_dist, auto_convert=auto_convert)


@pytest.fixture
def web_dist(tmp_path: Path) -> Path:
    d = tmp_path / "dist"
    d.mkdir()
    (d / "index.html").write_text("<!doctype html><title>Expression Lens</title>")
    return d


def test_health_and_model_info_when_ready(model_dir: Path, web_dist: Path):
    with TestClient(create_app(settings_for(model_dir, web_dist))) as client:
        r = client.get("/api/health")
        assert r.status_code == 200 and r.json()["model_ready"] is True
        info = client.get("/api/model").json()
        assert info["labels"][0] == "Angry" and info["inference"] == "browser"
        assert info["provenance"]["calibrated"] is False


def test_serves_only_whitelisted_model_files(model_dir: Path, web_dist: Path):
    with TestClient(create_app(settings_for(model_dir, web_dist))) as client:
        r = client.get("/model/emotion_model.onnx")
        assert r.status_code == 200 and r.content == (model_dir / "emotion_model.onnx").read_bytes()
        assert client.get("/model/emotion_model.json").json()["labels"][-1] == "Neutral"
        assert client.get("/model/emotion_model.h5").status_code == 404
        assert client.get("/model/..%2Fsecret").status_code == 404


def test_missing_model_reports_503_with_setup_hint(tmp_path: Path, web_dist: Path):
    empty = tmp_path / "empty-models"
    empty.mkdir()
    with TestClient(create_app(settings_for(empty, web_dist))) as client:
        r = client.get("/api/health")
        assert r.status_code == 503
        body = r.json()
        assert body["model_ready"] is False and "not found" in body["reason"]
        assert str(empty) not in r.text  # never leak server paths to the browser
        assert "emotion_app.convert" in body["hint"]
        assert client.get("/model/emotion_model.onnx").status_code == 503
        # the UI still loads so it can show the error
        assert client.get("/").status_code == 200


def test_auto_convert_from_h5_on_startup(model_dir: Path, web_dist: Path):
    (model_dir / "emotion_model.onnx").unlink()
    (model_dir / "emotion_model.json").unlink()
    with TestClient(create_app(settings_for(model_dir, web_dist, auto_convert=True))) as client:
        assert client.get("/api/health").status_code == 200
    assert (model_dir / "emotion_model.onnx").is_file()


def test_security_and_privacy_headers(model_dir: Path, web_dist: Path):
    with TestClient(create_app(settings_for(model_dir, web_dist))) as client:
        r = client.get("/")
        assert r.status_code == 200 and "Expression Lens" in r.text
        csp = r.headers["content-security-policy"]
        assert "connect-src 'self'" in csp and "'wasm-unsafe-eval'" in csp
        assert r.headers["permissions-policy"].startswith("camera=(self)")
        assert r.headers["referrer-policy"] == "no-referrer"
        assert client.get("/api/health").headers["cache-control"] == "no-cache"


def test_unbuilt_frontend_shows_build_instructions(model_dir: Path, tmp_path: Path):
    with TestClient(create_app(settings_for(model_dir, tmp_path / "nope"))) as client:
        r = client.get("/")
        assert r.status_code == 200 and "npm run build" in r.text


def test_no_upload_or_frame_endpoints_exist(model_dir: Path, web_dist: Path):
    """Inference is in the browser; the server must not accept images."""
    with TestClient(create_app(settings_for(model_dir, web_dist))) as client:
        for path in ("/api/predict", "/api/upload", "/api/frame"):
            assert client.post(path, content=b"x").status_code in (404, 405)
