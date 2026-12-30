"""Cấu hình trung tâm cho pipeline WikiCrop-KG và AI Local GGUF tùy chọn."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SQL_PATH = PROJECT_ROOT / "document" / "mediawiki_20261027.sql"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def _load_dotenv(env_path: Path) -> None:
    """Nạp biến môi trường từ tệp .env cục bộ nếu chưa được thiết lập sẵn trong shell."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


# Ưu tiên .env ngay trong repo, fallback sang $WIKICROP_HOME/.env và thư mục cha (bố cục /home/sv/wikicrop/.env)
_load_dotenv(PROJECT_ROOT / ".env")
if os.getenv("WIKICROP_HOME"):
    _load_dotenv(Path(os.getenv("WIKICROP_HOME", "")) / ".env")
_load_dotenv(PROJECT_ROOT.parent / ".env")


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_models_dir() -> Path:
    env_home = (os.getenv("WIKICROP_HOME") or "").strip()
    if env_home:
        candidate = Path(env_home) / "models"
        if candidate.exists():
            return candidate
    parent_models = PROJECT_ROOT.parent / "models"
    local_models = PROJECT_ROOT / "models"
    if local_models.exists():
        return local_models
    if parent_models.exists():
        return parent_models
    return local_models


@dataclass(frozen=True)
class Settings:
    """Cấu hình thực thi cục bộ, không dùng API key LLM ngoài."""

    project_root: Path = PROJECT_ROOT
    sql_path: Path = Path(os.getenv("WIKICROP_SQL_PATH", str(DEFAULT_SQL_PATH)))
    data_dir: Path = Path(os.getenv("WIKICROP_DATA_DIR", str(DEFAULT_DATA_DIR)))
    agy_executable: str = os.getenv("WIKICROP_AGY_BIN", r"C:\Users\Admin\AppData\Local\agy\bin\agy.exe")
    agy_model_pass1: str = os.getenv("WIKICROP_AGY_MODEL_PASS1", "gemini-4-hydrogen-medium")
    agy_model_pass2: str = os.getenv("WIKICROP_AGY_MODEL_PASS2", "gemini-4-hydrogen-high")
    agy_timeout_s: float = float(os.getenv("WIKICROP_AGY_TIMEOUT_S", "180"))
    agy_max_concurrency: int = int(os.getenv("WIKICROP_AGY_CONCURRENCY", "1"))
    neo4j_uri: str = os.getenv("WIKICROP_NEO4J_URI") or os.getenv("NEO4J_URI") or "bolt://127.0.0.1:17687"
    neo4j_user: str = (
        os.getenv("WIKICROP_NEO4J_USER")
        or os.getenv("NEO4J_USERNAME")
        or os.getenv("NEO4J_USER")
        or "neo4j"
    )
    neo4j_password: str = os.getenv("WIKICROP_NEO4J_PASSWORD") or os.getenv("NEO4J_PASSWORD") or "wikicrop_local_dev"
    neo4j_database: str = os.getenv("WIKICROP_NEO4J_DB") or os.getenv("NEO4J_DATABASE") or "neo4j"
    embedding_dim: int = int(os.getenv("WIKICROP_EMBED_DIM", "384"))
    embedding_backend: str = os.getenv("WIKICROP_EMBED_BACKEND", "auto")
    embedding_model: str = os.getenv("WIKICROP_EMBED_MODEL", "intfloat/multilingual-e5-small")
    wiki_base_url: str = os.getenv(
        "WIKICROP_WIKI_BASE_URL",
        "https://wikicrop.lab.io.vn/wikicrop/index.php",
    ).strip().rstrip("/")

    # Cấu hình AI Local (SLM GGUF qua llama-cpp-python; tự fallback tất định nếu thiếu/lỗi)
    local_ai_enabled: bool = _parse_bool_env("WIKICROP_LOCAL_AI_ENABLED", True)
    local_ai_gguf_path: Path = Path(
        os.getenv("WIKICROP_LOCAL_AI_GGUF_PATH", str(_default_models_dir() / "wikicrop_slm_active.gguf"))
    )
    local_ai_sha256: str = os.getenv("WIKICROP_LOCAL_AI_SHA256", "").strip().lower()
    local_ai_threads: int = max(1, min(8, int(os.getenv("WIKICROP_LOCAL_AI_THREADS", "6"))))
    local_ai_ctx: int = max(512, int(os.getenv("WIKICROP_LOCAL_AI_CTX", "2048")))
    local_ai_timeout_s: float = float(os.getenv("WIKICROP_LOCAL_AI_TIMEOUT_S", "20.0"))
    local_ai_family: str = os.getenv("WIKICROP_LOCAL_AI_FAMILY", "auto").strip().lower()
    local_ai_max_chunks: int = max(1, min(4, int(os.getenv("WIKICROP_LOCAL_AI_MAX_CHUNKS", "1"))))


settings = Settings()
