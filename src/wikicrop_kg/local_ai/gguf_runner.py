"""Runner GGUF an toàn ưu tiên tiến trình con `llama-server` (dynamic CPU SIMD) rồi fallback `llama-cpp-python` -> tất định."""

from __future__ import annotations

import atexit
import hashlib
import heapq
import importlib.util
import json
import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from wikicrop_kg.config import settings
from wikicrop_kg.core.contracts_v711 import SCHEMA_VERSION, schema_hash_v711

_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.IGNORECASE)
_GGUF_MAGIC = b"GGUF"
_LLAMA_SERVER_START_TIMEOUT_S = 30.0
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_SHA256_CACHE_LOCK = threading.Lock()
_QUEUE_WAIT_HOOK = threading.local()


def set_thread_queue_wait_hook(callback: Callable[[], None] | None) -> None:
    """Set the current thread's callback for local inference queue entry."""
    _QUEUE_WAIT_HOOK.callback = callback


def strip_thinking_tags(text: str) -> str:
    """Loại bỏ hoàn toàn thẻ `<think>...</think>` phòng rò rỉ từ họ mô hình Qwen3."""
    return _THINK_TAG_RE.sub("", text or "").strip()


def detect_model_family(model_path: str | Path, explicit_family: str = "auto") -> str:
    """Nhận diện họ mô hình (`qwen3` vs `qwen2.5` vs `generic`) để khóa đúng template `/no_think`."""
    fam = (explicit_family or "auto").strip().lower()
    if fam and fam != "auto":
        return fam
    p = Path(model_path)
    name = p.name.lower()
    if "qwen3" in name:
        return "qwen3"
    if "qwen" in name:
        return "qwen2.5"
    if "llama" in name:
        return "llama"
    # Tra cứu manifest_sha256.json cùng thư mục (vd `wikicrop_slm_active.gguf` copy từ `qwen3-1.7b-nothink-v2`)
    manifest_p = p.parent / "manifest_sha256.json"
    if manifest_p.is_file() and p.is_file():
        try:
            data = json.loads(manifest_p.read_text(encoding="utf-8"))
            target_size = p.stat().st_size
            target_sha = ""
            models_dict = data.get("models") or {}
            for info in models_dict.values():
                if not isinstance(info, dict):
                    continue
                if info.get("size_bytes") is not None:
                    if target_size != int(info["size_bytes"]):
                        continue
                elif info.get("size_mb") is not None:
                    if round(target_size / (1024 * 1024), 2) != float(info["size_mb"]):
                        continue
                else:
                    continue
                if not target_sha:
                    h = hashlib.sha256()
                    with p.open("rb") as fh:
                        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                            h.update(chunk)
                    target_sha = h.hexdigest().lower()
                if target_sha == str(info.get("sha256") or "").lower():
                    mfam = str(info.get("family") or "").strip().lower()
                    if mfam:
                        return mfam
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return "generic"


def _find_active_slm_pointer(default_path: Path | None = None) -> tuple[Path, Path] | None:
    """Locate (pointer_path, models_root) across local (<repo>/models) and server (<WIKICROP_HOME>/models) layouts."""
    candidates: list[Path] = [Path(settings.project_root) / "models"]
    if default_path is not None:
        candidates.append(Path(default_path).parent)
    cfg_gguf = getattr(settings, "local_ai_gguf_path", None)
    if cfg_gguf is not None:
        candidates.append(Path(cfg_gguf).parent)
    candidates.append(Path(settings.project_root).parent / "models")
    seen: set[Path] = set()
    for mdir in candidates:
        try:
            mroot = mdir.resolve()
        except OSError:
            continue
        if mroot in seen:
            continue
        seen.add(mroot)
        pfile = mroot / "active_slm.json"
        if pfile.is_file():
            return pfile, mroot
    return None


def _resolve_model_target(rel_path: str, models_root: Path) -> Path:
    """Resolve a GGUF path inside models_root while enforcing anti-traversal containment."""
    raw = Path(rel_path.strip())
    if raw.is_absolute():
        target = raw.resolve()
    else:
        base = models_root.parent if (raw.parts and raw.parts[0] == models_root.name) else models_root
        target = (base / raw).resolve()
    target.relative_to(models_root)
    if target == models_root or not target.is_file():
        raise ValueError("pointer_target_missing")
    return target


def _cached_file_sha256(path: Path) -> str:
    """Compute and cache SHA-256 keyed by (resolved_path, size, mtime_ns)."""
    resolved = path.resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    with _SHA256_CACHE_LOCK:
        cached = _SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with resolved.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    with _SHA256_CACHE_LOCK:
        _SHA256_CACHE[key] = actual
        if len(_SHA256_CACHE) > 128:
            _SHA256_CACHE.pop(next(iter(_SHA256_CACHE)))
    return actual


def resolve_active_slm_config(default_path: Path, default_sha256: str = "") -> tuple[Path, str, dict[str, Any]]:
    """Resolve the atomic active-model pointer, falling back to the configured GGUF."""
    fallback_path = Path(default_path)
    metadata: dict[str, Any] = {"schema_version": "", "schema_hash": "", "is_v711_model": False}
    found = _find_active_slm_pointer(fallback_path)
    if found is None:
        return fallback_path, (default_sha256 or "").strip().lower(), metadata
    pointer_path, models_root = found
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if not isinstance(pointer, dict):
            raise TypeError("pointer_not_object")
        rel_path = pointer.get("path")
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise TypeError("pointer_path_missing")
        target = _resolve_model_target(rel_path, models_root)
        sha = pointer.get("sha256", "")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha.strip()):
            raise TypeError("pointer_sha_invalid")
        if _cached_file_sha256(target) != sha.strip().lower():
            raise ValueError("pointer_sha_mismatch")
        schema_version = str(pointer.get("schema_version") or "")
        schema_hash = str(pointer.get("schema_hash") or "")
        metadata = {
            "schema_version": schema_version,
            "schema_hash": schema_hash,
            "is_v711_model": schema_version == SCHEMA_VERSION and schema_hash == schema_hash_v711(),
        }
        return target, sha.strip().lower(), metadata
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return fallback_path, (default_sha256 or "").strip().lower(), metadata


def resolve_premise_specialist_config() -> tuple[Path, str, dict[str, Any]] | None:
    """Resolve optional dedicated premise_specialist GGUF from models/active_slm.json."""
    found = _find_active_slm_pointer()
    if found is None:
        return None
    pointer_path, models_root = found
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if not isinstance(pointer, dict):
            return None
        spec = pointer.get("premise_specialist")
        if not isinstance(spec, dict):
            return None
        rel_path = spec.get("path")
        if not isinstance(rel_path, str) or not rel_path.strip():
            return None
        target = _resolve_model_target(rel_path, models_root)
        sha = spec.get("sha256", "")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha.strip()):
            return None
        if _cached_file_sha256(target) != sha.strip().lower():
            return None
        metadata = {
            "schema_version": str(spec.get("schema_version") or ""),
            "schema_hash": str(spec.get("schema_hash") or ""),
            "is_v711_model": bool(spec.get("is_v711_model", False)),
        }
        return target, sha.strip().lower(), metadata
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def verify_gguf_file(path: Path, expected_sha256: str = "", min_bytes: int = 1024 * 1024) -> tuple[bool, str]:
    """Validate GGUF shape and optional SHA-256, caching hashes for unchanged files."""
    try:
        resolved = path.resolve()
        if not resolved.is_file():
            return False, "missing_gguf_file"
        stat = resolved.stat()
        if stat.st_size < min_bytes:
            return False, f"gguf_too_small:{stat.st_size}"
        with resolved.open("rb") as fh:
            if fh.read(4) != _GGUF_MAGIC:
                return False, "invalid_gguf_magic"
        exp = (expected_sha256 or "").strip().lower()
        if exp:
            actual = _cached_file_sha256(resolved)
            if actual != exp:
                return False, f"sha256_mismatch:{actual[:12]}"
    except OSError as exc:
        return False, f"gguf_io_error:{exc}"
    return True, "ok"


class LocalSLMBackend(Protocol):
    """Giao diện tối giản cho backend sinh văn bản AI local (dùng thật hoặc mock trong test)."""

    model_name: str

    def is_available(self) -> bool: ...

    def status(self) -> dict[str, Any]: ...

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        json_mode: bool = False,
        timeout_s: float | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str | None, str, float]:
        """Trả về `(output_text_or_none, status_reason, latency_ms)`."""


def _find_llama_server_bin() -> Path | None:
    """Tìm binary `llama-server` theo thứ tự ưu tiên env -> $WIKICROP_HOME/bin -> models/tools -> PATH."""
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidates: list[Path] = []
    env_bin = (os.getenv("WIKICROP_LLAMA_SERVER_BIN") or "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    env_home = (os.getenv("WIKICROP_HOME") or "").strip()
    if env_home:
        candidates.append(Path(env_home) / "bin" / exe_name)
    candidates.append(settings.project_root / "models" / "tools" / "llama_cpp_b13494" / "bin" / exe_name)
    tools_dir = settings.project_root / "models" / "tools"
    if tools_dir.is_dir():
        candidates.extend(sorted(tools_dir.glob(f"llama_cpp_*/bin/{exe_name}"), reverse=True))
    which_bin = shutil.which("llama-server")
    if which_bin:
        candidates.append(Path(which_bin))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LocalGGUFRunner:
    """Wrapper an toàn ưu tiên tiến trình con `llama-server` (dynamic SIMD), sau đó `llama_cpp.Llama`, rồi fallback tất định."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        enabled: bool | None = None,
        expected_sha256: str | None = None,
        n_threads: int | None = None,
        n_ctx: int | None = None,
        timeout_s: float | None = None,
        family: str | None = None,
        n_gpu_layers: int = 0,
        lock_wait_s: float = 0.3,
        llama_server_bin: Path | str | None = None,
    ) -> None:
        self.enabled = settings.local_ai_enabled if enabled is None else bool(enabled)
        self.schema_version = ""
        self.schema_hash = ""
        self.is_v711_model = False
        if model_path is None:
            self.model_path, resolved_sha, model_metadata = resolve_active_slm_config(
                settings.local_ai_gguf_path,
                settings.local_ai_sha256 if expected_sha256 is None else expected_sha256,
            )
            self.schema_version = model_metadata["schema_version"]
            self.schema_hash = model_metadata["schema_hash"]
            self.is_v711_model = model_metadata["is_v711_model"]
        else:
            self.model_path = Path(model_path)
            resolved_sha = settings.local_ai_sha256 if expected_sha256 is None else expected_sha256
        self.expected_sha256 = resolved_sha.strip().lower()
        self.n_threads = max(1, min(8, int(n_threads if n_threads is not None else settings.local_ai_threads)))
        self.n_ctx = max(512, int(n_ctx if n_ctx is not None else max(4096, settings.local_ai_ctx)))
        self.timeout_s = float(timeout_s if timeout_s is not None else settings.local_ai_timeout_s)
        self.family = detect_model_family(self.model_path, family or settings.local_ai_family)
        self.n_gpu_layers = int(n_gpu_layers)
        self.lock_wait_s = float(lock_wait_s)
        self.model_name = self.model_path.stem if self.model_path else "none"
        self._explicit_server_bin = Path(llama_server_bin) if llama_server_bin else None

        # Legacy external busy-gate lock (used by existing tests in test_local_ai_fidelity.py &
        # test_v711_local_ai_multihop_and_fixes.py); backend execution & shutdown use
        # `_exec_lock` + the sole owner queue below.
        self._lock = threading.Lock()
        self._exec_lock = threading.Lock()
        self._queue_condition = threading.Condition()
        self._queue: list[tuple[int, int, dict[str, Any]]] = []
        self._queue_sequence = 0
        self._queue_thread: threading.Thread | None = None
        self._init_lock = threading.Lock()
        self._llm: Any = None
        self._server_proc: subprocess.Popen[bytes] | None = None
        self._server_url: str = ""
        self._server_api_key: str = ""
        self._backend_kind: str = ""
        self._atexit_registered = False
        self._init_attempted = False
        self._restart_count = 0
        self._max_restarts = 2
        self._unavailable_reason: str = ""
        self._closed = False

        if not self.enabled:
            self._unavailable_reason = "disabled_by_config"

    def _resolve_server_bin(self) -> Path | None:
        if self._explicit_server_bin is not None:
            return self._explicit_server_bin if self._explicit_server_bin.is_file() else None
        return _find_llama_server_bin()

    def _is_loaded(self) -> bool:
        if self._server_proc is not None and self._server_proc.poll() is None:
            return True
        return self._llm is not None

    def close(self) -> None:
        """Dừng sạch tiến trình con `llama-server` (nếu có) để không rò rỉ tiến trình nền / RAM."""
        pending_jobs: list[dict[str, Any]] = []
        with self._queue_condition:
            self._closed = True
            if self.enabled and not self._unavailable_reason:
                self._unavailable_reason = "unavailable"
            while self._queue:
                _, _, qjob = heapq.heappop(self._queue)
                if not qjob["started"].is_set():
                    qjob["abandoned"] = True
                    qjob["result"] = (None, "unavailable", 0.0)
                    pending_jobs.append(qjob)
            for qjob in pending_jobs:
                qjob["done"].set()
            self._queue_condition.notify_all()
        with self._exec_lock, self._init_lock:
            proc = self._server_proc
            self._server_proc = None
            self._server_url = ""
            self._server_api_key = ""
            self._llm = None
            atexit_registered = self._atexit_registered
            self._atexit_registered = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        if atexit_registered:
            try:
                atexit.unregister(self.close)
            except ValueError:
                pass

    def _start_llama_server(self, bin_path: Path, eff_threads: int) -> tuple[bool, str]:
        port = _pick_free_loopback_port()
        api_key = secrets.token_urlsafe(24)
        cmd = [
            str(bin_path.resolve()),
            "-m",
            str(self.model_path.resolve()),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(self.n_ctx),
            "-b",
            "512",
            "-ub",
            "256",
            "-t",
            str(eff_threads),
            "-np",
            "1",
            "-ngl",
            str(self.n_gpu_layers),
            "--no-webui",
            "--offline",
            "--log-disable",
            "--api-key",
            api_key,
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(bin_path.parent),
                creationflags=creationflags,
            )
        except OSError as exc:
            return False, f"llama_server_spawn_failed:{type(exc).__name__}"

        url_base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + _LLAMA_SERVER_START_TIMEOUT_S
        headers = {"Authorization": f"Bearer {api_key}"}
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False, f"llama_server_exited:{proc.returncode}"
            try:
                req = urllib.request.Request(f"{url_base}/health", headers=headers, method="GET")
                with _NO_PROXY_OPENER.open(req, timeout=1.5) as resp:
                    if resp.status == 200:
                        self._server_proc = proc
                        self._server_url = url_base
                        self._server_api_key = api_key
                        self._backend_kind = "llama_server"
                        if not self._atexit_registered:
                            atexit.register(self.close)
                            self._atexit_registered = True
                        return True, ""
            except (urllib.error.URLError, OSError, TimeoutError):
                pass
            time.sleep(0.15)

        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
            except OSError:
                pass
        return False, "llama_server_health_timeout"

    def _ensure_loaded(self) -> bool:
        """Tầng 1 (llama-server dynamic SIMD) -> Tầng 2 (llama-cpp-python) -> Tầng 3 (fallback tất định)."""
        if not self.enabled:
            self._unavailable_reason = "disabled_by_config"
            return False
        if self._closed:
            self._unavailable_reason = self._unavailable_reason or "unavailable"
            return False
        if self._is_loaded():
            return True
        with self._init_lock:
            if self._closed:
                self._unavailable_reason = self._unavailable_reason or "unavailable"
                return False
            if self._is_loaded():
                return True
            if self._server_proc is not None and self._server_proc.poll() is not None:
                # Reap dead/zombie llama-server child before bounded restart
                try:
                    self._server_proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                self._server_proc = None
                self._server_url = ""
                self._server_api_key = ""
                if self._restart_count < self._max_restarts:
                    self._restart_count += 1
                    self._init_attempted = False
            if self._init_attempted:
                return False
            self._init_attempted = True

            ok_file, reason = verify_gguf_file(self.model_path, self.expected_sha256)
            if not ok_file:
                self._unavailable_reason = reason
                return False

            # Khóa CPU nhẹ để không tranh chấp với plantdb và dịch vụ embedding
            eff_threads = min(self.n_threads, max(1, (os.cpu_count() or 2) // 2 or 1))

            # Ưu tiên 1: tiến trình con llama-server chính thức (an toàn với mọi đời CPU x86_64)
            server_bin = self._resolve_server_bin()
            server_err = ""
            if server_bin is not None:
                ok_srv, srv_reason = self._start_llama_server(server_bin, eff_threads)
                if ok_srv:
                    self._unavailable_reason = ""
                    return True
                server_err = srv_reason

            # Ưu tiên 2: llama_cpp.Llama in-process nếu có wheel tương thích CPU
            try:
                from llama_cpp import Llama
            except (ImportError, OSError) as exc:  # pragma: no cover - tùy môi trường có cài extra [local_ai]
                self._unavailable_reason = server_err or f"llama_cpp_unavailable:{type(exc).__name__}"
                return False
            try:
                self._llm = Llama(
                    model_path=str(self.model_path),
                    n_ctx=self.n_ctx,
                    n_threads=eff_threads,
                    n_batch=256,
                    use_mmap=True,
                    n_gpu_layers=self.n_gpu_layers,
                    verbose=False,
                )
                self._backend_kind = "llama_cpp"
                self._unavailable_reason = ""
                return True
            except (OSError, RuntimeError, ValueError) as exc:
                self._unavailable_reason = server_err or f"llama_init_failed:{type(exc).__name__}"
                self._llm = None
                return False

    def is_available(self) -> bool:
        if not self.enabled or self._closed:
            return False
        if self._is_loaded():
            return True
        if self._server_proc is not None and self._server_proc.poll() is not None and self._restart_count < self._max_restarts:
            return True
        if self._init_attempted:
            return False
        ok_file, reason = verify_gguf_file(self.model_path, self.expected_sha256)
        if not ok_file:
            self._unavailable_reason = reason
            return False
        if self._resolve_server_bin() is not None:
            return True
        try:
            if importlib.util.find_spec("llama_cpp") is None:
                self._unavailable_reason = "no_llama_runtime_installed"
                return False
        except (ImportError, ValueError):
            self._unavailable_reason = "llama_cpp_check_failed"
            return False
        return True

    def warmup(self) -> tuple[bool, float]:
        """Khởi động sẵn backend (tách riêng `cold_start_ms` khỏi độ trễ suy luận steady-state)."""
        t0 = time.perf_counter()
        ok = self._ensure_loaded()
        return ok, round((time.perf_counter() - t0) * 1000.0, 1)

    def status(self) -> dict[str, Any]:
        avail = self.is_available()
        resolved_backend = self._backend_kind or (
            "llama_server" if self._resolve_server_bin() is not None else "llama_cpp"
        )
        return {
            "enabled": self.enabled,
            "available": avail,
            "loaded": self._is_loaded(),
            "backend": resolved_backend if avail else None,
            "model_name": self.model_name if avail else None,
            "model_path": str(self.model_path) if self.enabled else None,
            "family": self.family,
            "schema_version": self.schema_version,
            "schema_hash": self.schema_hash,
            "is_v711_model": self.is_v711_model,
            "n_threads": self.n_threads,
            "fallback_reason": "" if avail else (self._unavailable_reason or "unavailable"),
        }

    def _format_chatml_prompt(self, system_prompt: str, user_prompt: str) -> str:
        """Tạo prompt ChatML; khóa cứng chế độ `/no_think` cho Qwen3 (F-56)."""
        sys_txt = system_prompt.strip()
        usr_txt = user_prompt.strip()
        if self.family == "qwen3":
            if not usr_txt.endswith("/no_think"):
                usr_txt = f"{usr_txt}\n/no_think"
            return (
                f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
                f"<|im_start|>user\n{usr_txt}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        if self.family == "llama":
            return (
                f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_txt}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{usr_txt}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        return (
            f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
            f"<|im_start|>user\n{usr_txt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def _call_llama_server(
        self,
        prompt_str: str,
        *,
        max_tokens: int,
        temperature: float,
        stop_tokens: list[str],
        json_mode: bool,
        timeout_s: float,
        json_schema: dict[str, Any] | None = None,
        server_url: str | None = None,
        server_api_key: str | None = None,
    ) -> str:
        eff_url = self._server_url if server_url is None else server_url
        eff_key = self._server_api_key if server_api_key is None else server_api_key
        eff_temp = 0.0 if json_mode else min(0.35, max(0.0, float(temperature)))
        payload: dict[str, Any] = {
            "prompt": prompt_str,
            "n_predict": int(max_tokens),
            "temperature": eff_temp,
            "top_p": 0.85,
            "repeat_penalty": 1.05,
            "cache_prompt": True,
            "stop": stop_tokens,
            "stream": False,
        }
        if json_mode and isinstance(json_schema, dict) and json_schema:
            payload["json_schema"] = json_schema
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {eff_key}",
        }
        req = urllib.request.Request(f"{eff_url}/completion", data=data, headers=headers, method="POST")
        try:
            with _NO_PROXY_OPENER.open(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            if not (json_mode and json_schema and exc.code in {400, 422, 500}):
                raise
            fallback_payload = dict(payload)
            fallback_payload.pop("json_schema", None)
            fallback_data = json.dumps(fallback_payload, ensure_ascii=False).encode("utf-8")
            fallback_req = urllib.request.Request(
                f"{eff_url}/completion", data=fallback_data, headers=headers, method="POST"
            )
            with _NO_PROXY_OPENER.open(fallback_req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
        return str(body.get("content") or "")

    def _ensure_queue_worker(self) -> None:
        with self._queue_condition:
            if self._closed:
                return
            if self._queue_thread is not None and self._queue_thread.is_alive():
                return
            self._queue_thread = threading.Thread(
                target=self._queue_worker, name=f"gguf-owner-{id(self):x}", daemon=True
            )
            self._queue_thread.start()

    def _queue_worker(self) -> None:
        while True:
            with self._queue_condition:
                while not self._queue and not self._closed:
                    self._queue_condition.wait()
                if self._closed and not self._queue:
                    return
                _, _, job = heapq.heappop(self._queue)
                done = job["done"]
                cancel_event = job["cancel_event"]
                if self._closed:
                    if not job["started"].is_set():
                        job["abandoned"] = True
                    job["result"] = (None, "unavailable", 0.0)
                    done.set()
                    self._queue_condition.notify_all()
                    continue
                if job.get("abandoned") or (cancel_event is not None and cancel_event.is_set()):
                    job["result"] = (
                        None,
                        "cancelled" if (cancel_event is not None and cancel_event.is_set()) else "busy_queue",
                        0.0,
                    )
                    done.set()
                    self._queue_condition.notify_all()
                    continue
                job["started"].set()
                job["deadline_mono"] = min(
                    float(job.get("overall_cap_mono", job["deadline_mono"])),
                    time.monotonic() + float(job.get("exec_budget", 0.0)),
                )
                self._queue_condition.notify_all()
            started = time.perf_counter()
            try:
                if self._closed:
                    result = (None, "unavailable", 0.0)
                elif cancel_event is not None and cancel_event.is_set():
                    result = (None, "cancelled", 0.0)
                elif job["deadline_mono"] - time.monotonic() <= 0:
                    result = (None, "timeout_fallback", 0.0)
                else:
                    with self._exec_lock:
                        remaining_budget = job["deadline_mono"] - time.monotonic()
                        if self._closed:
                            result = (None, "unavailable", 0.0)
                        elif cancel_event is not None and cancel_event.is_set():
                            result = (None, "cancelled", (time.perf_counter() - started) * 1000.0)
                        elif remaining_budget <= 0:
                            result = (None, "timeout_fallback", (time.perf_counter() - started) * 1000.0)
                        else:
                            with self._init_lock:
                                srv_url = self._server_url
                                srv_key = self._server_api_key
                                llm_inst = self._llm
                                unavail = self._unavailable_reason
                            if job["kind"] == "llama_server":
                                if not srv_url:
                                    result = (None, unavail or "unavailable", 0.0)
                                else:
                                    raw = self._call_llama_server(
                                        job["prompt"], max_tokens=job["max_tokens"], temperature=job["temperature"],
                                        stop_tokens=job["stop_tokens"], json_mode=job["json_mode"],
                                        timeout_s=remaining_budget, json_schema=job["json_schema"],
                                        server_url=srv_url, server_api_key=srv_key,
                                    )
                                    if cancel_event is not None and cancel_event.is_set():
                                        result = (None, "cancelled", (time.perf_counter() - started) * 1000.0)
                                    else:
                                        result = (strip_thinking_tags(raw), "ok", (time.perf_counter() - started) * 1000.0)
                            elif llm_inst is None:
                                result = (None, unavail or "unavailable", 0.0)
                            else:
                                eff_temp = 0.0 if job["json_mode"] else min(0.35, max(0.0, float(job["temperature"])))
                                response = llm_inst(
                                    job["prompt"], max_tokens=int(job["max_tokens"]), temperature=eff_temp,
                                    top_p=0.85, repeat_penalty=1.05, stop=job["stop_tokens"],
                                )
                                if cancel_event is not None and cancel_event.is_set():
                                    result = (None, "cancelled", (time.perf_counter() - started) * 1000.0)
                                else:
                                    raw = str((response.get("choices") or [{}])[0].get("text") or "")
                                    result = (strip_thinking_tags(raw), "ok", (time.perf_counter() - started) * 1000.0)
            except (RuntimeError, ValueError, OSError, KeyError, IndexError, MemoryError, TypeError, TimeoutError) as exc:
                result = (None, f"inference_error:{type(exc).__name__}", (time.perf_counter() - started) * 1000.0)
            except Exception as exc:  # noqa: BLE001 - keep the sole owner alive on backend failures
                logging.getLogger(__name__).warning("Unexpected local AI backend error: %s", type(exc).__name__)
                result = (None, f"inference_error:{type(exc).__name__}", (time.perf_counter() - started) * 1000.0)
            with self._queue_condition:
                job["result"] = result
                done.set()
                self._queue_condition.notify_all()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        json_mode: bool = False,
        timeout_s: float | None = None,
        json_schema: dict[str, Any] | None = None,
        lock_wait_s: float | None = None,
        cancel_event: threading.Event | None = None,
        priority: int = 10,
    ) -> tuple[str | None, str, float]:
        t0 = time.perf_counter()
        if cancel_event is not None and cancel_event.is_set():
            return None, "cancelled", 0.0
        if self._closed:
            return None, "unavailable", 0.0
        exec_budget = max(0.0, float(timeout_s if timeout_s is not None else self.timeout_s))
        start_mono = time.monotonic()
        wait_limit = self.lock_wait_s if lock_wait_s is None else max(0.0, float(lock_wait_s))
        # Verifier calls have highest priority and must survive short caller-side queue caps.
        if int(priority) <= 0:
            wait_limit = max(wait_limit, 2.0)
        queue_deadline = start_mono + wait_limit
        overall_cap = start_mono + (
            exec_budget + wait_limit if wait_limit > exec_budget else max(exec_budget, wait_limit)
        )
        end_deadline = overall_cap
        # Keep `self._lock` strictly as the legacy external busy-gate while `self._exec_lock` +
        # the sole owner queue serialize backend execution and shutdown.
        lock_timeout = max(0.0, queue_deadline - time.monotonic())
        if not self._lock.acquire(timeout=lock_timeout):
            return None, "busy_lock_fallback", (time.perf_counter() - t0) * 1000.0
        self._lock.release()
        if self._closed:
            return None, "unavailable", (time.perf_counter() - t0) * 1000.0
        if not self._ensure_loaded():
            return None, self._unavailable_reason or "unavailable", (time.perf_counter() - t0) * 1000.0
        if time.monotonic() >= end_deadline:
            return None, "timeout_fallback", (time.perf_counter() - t0) * 1000.0
        prompt_str = self._format_chatml_prompt(system_prompt, user_prompt)
        stop_tokens = ["<|eot_id|>"] if self.family == "llama" else ["<|im_end|>", "<|endoftext|>"]
        job: dict[str, Any] = {
            "done": threading.Event(), "started": threading.Event(), "cancel_event": cancel_event,
            "kind": "llama_server" if self._backend_kind == "llama_server" and self._server_proc is not None else "llama_cpp",
            "prompt": prompt_str, "max_tokens": max_tokens, "temperature": temperature,
            "stop_tokens": stop_tokens, "json_mode": json_mode, "deadline_mono": end_deadline,
            "exec_budget": exec_budget, "overall_cap_mono": overall_cap,
            "json_schema": json_schema,
        }
        hook = getattr(_QUEUE_WAIT_HOOK, "callback", None)
        if hook is not None:
            try:
                hook()
            except Exception as exc:  # noqa: BLE001 - progress hooks must not block inference
                logging.getLogger(__name__).warning("Local AI queue-wait hook failed: %s", type(exc).__name__)
        with self._queue_condition:
            if self._closed:
                return None, "unavailable", (time.perf_counter() - t0) * 1000.0
            self._ensure_queue_worker()
            self._queue_sequence += 1
            heapq.heappush(self._queue, (int(priority), self._queue_sequence, job))
            self._queue_condition.notify_all()
            while not job["done"].is_set():
                if self._closed:
                    if not job["started"].is_set():
                        job["abandoned"] = True
                    return None, "unavailable", (time.perf_counter() - t0) * 1000.0
                if cancel_event is not None and cancel_event.is_set():
                    if not job["started"].is_set():
                        job["abandoned"] = True
                    return None, "cancelled", (time.perf_counter() - t0) * 1000.0
                started = job["started"].is_set()
                active_deadline = float(job.get("deadline_mono", end_deadline)) if started else queue_deadline
                remaining = active_deadline - time.monotonic()
                if remaining <= 0:
                    if job["done"].is_set():
                        break
                    status = "timeout_fallback" if started or end_deadline <= queue_deadline else "busy_queue"
                    if not started:
                        job["abandoned"] = True
                    return None, status, (time.perf_counter() - t0) * 1000.0
                wait_slice = min(0.025, remaining) if cancel_event is not None else remaining
                self._queue_condition.wait(timeout=wait_slice)
        result = job.get("result", (None, "busy_queue", 0.0))
        if result[1] != "ok":
            return result[0], result[1], (time.perf_counter() - t0) * 1000.0
        # Caller waited for its execution budget and received a valid `"ok"` result; do not discard on timer jitter.
        return result
