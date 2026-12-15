"""Cấu hình trung tâm cho pipeline WikiCrop-KG v5.1."""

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


_load_dotenv(PROJECT_ROOT / ".env")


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


settings = Settings()
