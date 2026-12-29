"""FastAPI server: serves the built web UI, the ONNX model, and health/metadata APIs.

Camera frames never reach this server. Face detection and expression
classification run in the browser; the server only hands out static files and
reports whether the model is present and valid.

Run:  python -m emotion_app.server     (or: uvicorn emotion_app.server:app)
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Settings, load_settings
from .convert import ModelFileError, UnsupportedModelError, convert
from .inference import SETUP_HINT, ExpressionClassifier, ModelUnavailable

log = logging.getLogger("expression_lens")

# 'wasm-unsafe-eval' is required to compile WebAssembly (ONNX Runtime, MediaPipe).
# connect-src 'self' also guarantees the page cannot send data to any other host.
CSP = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self' 'wasm-unsafe-eval'",
        "worker-src 'self' blob:",
        "connect-src 'self'",
        "img-src 'self' blob: data:",
        "media-src 'self' blob:",
        "style-src 'self'",
        "font-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
        "form-action 'none'",
    ]
)

SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Opener-Policy": "same-origin",
}

MODEL_FILES = {"emotion_model.onnx": "application/octet-stream", "emotion_model.json": "application/json"}


@dataclass
class ModelState:
    classifier: ExpressionClassifier | None = None
    reason: str | None = None
    hint: str | None = None

    @property
    def ready(self) -> bool:
        return self.classifier is not None


def load_model_state(settings: Settings) -> ModelState:
    """Load and validate the model; convert from .h5 first if needed and allowed."""
    missing = not settings.onnx_path.is_file() or not settings.contract_path.is_file()
    if missing and settings.auto_convert and settings.h5_path.is_file():
        log.info("ONNX model not found; converting %s", settings.h5_path.name)
        try:
            convert(settings.h5_path, settings.model_dir)
        except (ModelFileError, UnsupportedModelError, RuntimeError) as exc:
            log.error("model conversion failed: %s", exc)
            return ModelState(reason="Converting emotion_model.h5 failed (see server log)", hint=SETUP_HINT)
    try:
        classifier = ExpressionClassifier(settings.onnx_path, settings.contract_path)
    except ModelUnavailable as exc:
        log.error("model unavailable: %s (model folder: %s)", exc.reason, settings.model_dir)
        log.error("setup: %s", exc.hint)
        return ModelState(reason=exc.reason, hint=exc.hint)
    log.info(
        "model ready: %s (%s parameters, labels=%s)",
        settings.onnx_path.name,
        classifier.contract.get("parameters"),
        ",".join(classifier.labels),
    )
    return ModelState(classifier=classifier)


def _frontend_missing_page(settings: Settings) -> str:
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Expression Lens: build needed</title>
<body style="font:16px/1.5 system-ui;max-width:42rem;margin:4rem auto;padding:0 1rem">
<h1>The web interface has not been built yet</h1>
<p>The API is running, but <code>{settings.web_dist}</code> does not exist. Build the frontend:</p>
<pre>cd web
npm install
npm run build</pre>
<p>Then reload this page. For development with hot reload, run <code>npm run dev</code> in <code>web/</code>.</p>
</body></html>"""


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = load_model_state(settings)
        yield
        app.state.model = ModelState(reason="server shutting down")

    app = FastAPI(title="Expression Lens", version=__version__, lifespan=lifespan, docs_url="/api/docs", redoc_url=None)
    app.state.settings = settings
    app.state.model = ModelState(reason="model not loaded yet", hint=SETUP_HINT)

    @app.middleware("http")
    async def headers_and_logging(request: Request, call_next):
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # Log method and path only. No bodies, no query strings.
            log.exception("unhandled error on %s %s", request.method, request.url.path)
            response = JSONResponse({"error": "internal_error"}, status_code=500)
        for key, value in SECURITY_HEADERS.items():
            response.headers.setdefault(key, value)
        path = request.url.path
        if path.startswith("/assets/") or path.startswith("/vendor/"):
            response.headers.setdefault("Cache-Control", "public, max-age=604800")
        elif path.startswith("/model/") or path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        log.debug("%s %s -> %s (%.1f ms)", request.method, path, response.status_code, (time.perf_counter() - start) * 1e3)
        return response

    def unavailable(state: ModelState) -> JSONResponse:
        return JSONResponse(
            {"status": "model_unavailable", "model_ready": False, "reason": state.reason, "hint": state.hint},
            status_code=503,
        )

    @app.get("/api/health")
    def health(request: Request) -> Any:
        state: ModelState = request.app.state.model
        if not state.ready:
            return unavailable(state)
        return {"status": "ok", "model_ready": True, "version": __version__}

    @app.get("/api/model")
    def model_info(request: Request) -> Any:
        state: ModelState = request.app.state.model
        if not state.ready:
            return unavailable(state)
        contract = state.classifier.contract
        return {
            "labels": contract["labels"],
            "input": contract["input"],
            "parameters": contract.get("parameters"),
            "provenance": contract.get("provenance"),
            "thresholds": {"min_top_score": contract.get("min_top_score"), "min_margin": contract.get("min_margin")},
            "onnx_sha256": contract.get("onnx_sha256"),
            "source_sha256": contract.get("source_sha256"),
            "inference": "browser",
        }

    @app.get("/model/{name}")
    def model_file(name: str, request: Request) -> Response:
        if name not in MODEL_FILES:
            return JSONResponse({"error": "not_found"}, status_code=404)
        state: ModelState = request.app.state.model
        if not state.ready:
            return unavailable(state)
        return FileResponse(settings.model_dir / name, media_type=MODEL_FILES[name])

    if (settings.web_dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=settings.web_dist, html=True), name="web")
    else:
        log.warning("web UI not built: %s is missing (run `npm run build` in web/)", settings.web_dist)

        @app.get("/", response_class=HTMLResponse)
        def frontend_missing() -> str:
            return _frontend_missing_page(settings)

    return app


def configure_logging(level: str) -> None:
    logging.basicConfig(level=level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")


app = create_app()


def main() -> None:
    import uvicorn

    settings = load_settings()
    configure_logging(settings.log_level)
    # access_log is off: our middleware logs method/path/status at debug level only.
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level=settings.log_level, access_log=False)


if __name__ == "__main__":
    main()
