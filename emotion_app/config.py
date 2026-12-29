"""Runtime configuration from environment variables. There are no secrets in this app."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    web_dist: Path
    host: str
    port: int
    log_level: str
    auto_convert: bool

    @property
    def onnx_path(self) -> Path:
        return self.model_dir / "emotion_model.onnx"

    @property
    def contract_path(self) -> Path:
        return self.model_dir / "emotion_model.json"

    @property
    def h5_path(self) -> Path:
        return self.model_dir / "emotion_model.h5"


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_settings(env: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ if env is None else env)
    return Settings(
        model_dir=Path(env.get("EXPRESSION_MODEL_DIR", ROOT / "models")).resolve(),
        web_dist=Path(env.get("EXPRESSION_WEB_DIST", ROOT / "web" / "dist")).resolve(),
        host=env.get("HOST", "127.0.0.1"),
        port=int(env.get("PORT", "8000")),
        log_level=env.get("LOG_LEVEL", "info").lower(),
        auto_convert=_bool(env.get("EXPRESSION_AUTO_CONVERT"), True),
    )
