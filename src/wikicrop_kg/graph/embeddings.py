"""Sinh vector nhúng cục bộ cho :DoanVanBan (hỗ trợ model ngữ nghĩa tiếng Việt via transformers và hashing fallback)."""

from __future__ import annotations

import hashlib
import math
import re
import sys
import threading
import unicodedata
from collections.abc import Callable
from typing import Any


def deterministic_local_embedding(text: str, dim: int = 384, *, nonzero_fallback: bool = False) -> list[float]:
    """Tạo vector nhúng hashing n-gram chuẩn L2 (nhanh, offline, dùng cho test & fallback)."""
    vec = [0.0] * dim
    raw_txt = unicodedata.normalize("NFC", (text or "").strip())
    norm_txt = re.sub(r"[^\w\s]", " ", raw_txt.lower(), flags=re.UNICODE)
    norm_txt = re.sub(r"\s+", " ", norm_txt).strip()
    if not norm_txt and not nonzero_fallback:
        return vec
    fallback_tokens = [t for t in norm_txt.split(" ") if t] if norm_txt else ([ch for ch in raw_txt if not ch.isspace()] or ["__empty__"])
    has_accents = any(ord(ch) > 127 for ch in norm_txt)
    stopwords = {"la", "gi", "cua", "va", "cac", "nhung", "co", "duoc", "cho", "voi", "tren", "tai", "khi", "de", "ve", "nhu", "the", "nao", "bao", "nhieu", "cay", "can", "nen", "hay", "hoac", "bang", "tu", "den", "mot", "duoi", "sau", "truoc"}
    accented_stopwords = {
        "là", "gì", "của", "và", "các", "những", "có", "được", "trong",
        "cho", "với", "trên", "tại", "khi", "để", "về", "như", "thế", "nào",
        "bao", "nhiêu", "cần", "nên", "hay", "hoặc", "bằng", "từ", "đến",
        "một", "dưới", "sau", "trước",
    }

    if has_accents:
        tokens = [token for token in norm_txt.split(" ") if token and token not in accented_stopwords]
    else:
        tokens = [token for token in norm_txt.split(" ") if token and token not in stopwords]
    if not tokens:
        if not nonzero_fallback:
            return vec
        tokens = fallback_tokens
    for i, tok in enumerate(tokens):
        h1 = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "big")
        vec[h1 % dim] += 1.0
        if i + 1 < len(tokens):
            bg = f"{tok} {tokens[i + 1]}"
            h2 = int.from_bytes(hashlib.blake2b(bg.encode("utf-8"), digest_size=8).digest(), "big")
            vec[h2 % dim] += 0.7
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        if nonzero_fallback and dim > 0:
            vec[0] = 1.0
        norm = 1.0
    return [round(v / norm, 6) for v in vec]


def _disable_broken_optional_torch_deps(torch_mod: Any) -> None:
    """Tránh crash khi torchvision/torchao cài sẵn trên máy lệch phiên bản với torch hiện tại."""
    try:
        import transformers.utils as tu
        import transformers.utils.import_utils as iu
    except ImportError:
        return
    if not hasattr(getattr(torch_mod, "library", None), "register_fake"):
        iu._torchvision_available = False
        iu.is_torchvision_available = lambda: False
        tu.is_torchvision_available = lambda: False
    if not hasattr(getattr(torch_mod, "serialization", None), "add_safe_globals"):
        iu._torchao_available = False
        iu.is_torchao_available = lambda: False
        tu.is_torchao_available = lambda: False


class LocalTransformersEmbedder:
    """Bộ nhúng ngữ nghĩa chạy 100% cục bộ bằng PyTorch + HuggingFace Transformers (0 API key)."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        *,
        local_files_only: bool = False,
        device: str | None = None,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.is_e5 = "e5" in model_name.lower()

        import torch

        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        if tokenizer is not None and model is not None:
            self.tokenizer = tokenizer
            self.model = model
        else:
            _disable_broken_optional_torch_deps(torch)
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
            self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)

        if hasattr(self.model, "to"):
            self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()
        self.dim = int(getattr(getattr(self.model, "config", None), "hidden_size", 384))
        self._encode_lock = threading.RLock()

    def _encode(self, texts: list[str], *, batch_size: int = 64) -> list[list[float]]:
        if not texts:
            return []
        with self._encode_lock:
            return self._encode_locked(texts, batch_size=batch_size)

    def _encode_locked(self, texts: list[str], *, batch_size: int) -> list[list[float]]:
        torch = self._torch
        out_vecs: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded_dev = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                outputs = self.model(**encoded_dev)
                token_emb = outputs.last_hidden_state
                mask = encoded_dev["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
                summed = torch.sum(token_emb * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            for row in normalized.cpu().tolist():
                out_vecs.append([round(float(x), 6) for x in row])
        return out_vecs

    def embed_passages(self, texts: list[str], *, batch_size: int = 64) -> list[list[float]]:
        """Nhúng các đoạn :DoanVanBan (tự thêm tiền tố 'passage: ' cho họ E5, chống lặp tiền tố)."""
        if self.is_e5:
            prepped = [t if t.lstrip().lower().startswith("passage:") else f"passage: {t}" for t in texts]
        else:
            prepped = list(texts)
        return self._encode(prepped, batch_size=batch_size)

    def embed_query(self, query: str) -> list[float]:
        """Nhúng câu truy vấn tìm kiếm vector Neo4j (tự thêm tiền tố 'query: ' cho họ E5, chống lặp tiền tố)."""
        if self.is_e5:
            text = query if query.lstrip().lower().startswith("query:") else f"query: {query}"
        else:
            text = query
        vecs = self._encode([text], batch_size=1)
        return vecs[0] if vecs else [0.0] * self.dim


_EMBEDDER_CACHE: dict[tuple[str, str], LocalTransformersEmbedder] = {}
_EMBEDDER_CACHE_LOCK = threading.RLock()


def _get_or_load_embedder(model_name: str, *, local_files_only: bool, device: str | None = None) -> LocalTransformersEmbedder:
    key = (model_name, device or "auto")
    with _EMBEDDER_CACHE_LOCK:
        cached = _EMBEDDER_CACHE.get(key)
        if cached is not None and isinstance(LocalTransformersEmbedder, type) and isinstance(cached, LocalTransformersEmbedder):
            return cached
        if device is not None:
            emb = LocalTransformersEmbedder(model_name, local_files_only=local_files_only, device=device)
        else:
            emb = LocalTransformersEmbedder(model_name, local_files_only=local_files_only)
        _EMBEDDER_CACHE[key] = emb
        return emb


def build_passage_embedder(
    backend: str = "auto",
    model_name: str | None = None,
    dim: int | None = None,
) -> tuple[Callable[[list[str]], list[list[float]]], str, int]:
    """
    Khởi tạo bộ nhúng hàng loạt cho :DoanVanBan.
    Trả về (embed_batch_fn, backend_used, actual_dim).
    """
    target_dim = int(dim or 384)
    mdl = model_name or "intfloat/multilingual-e5-small"
    mode = (backend or "auto").strip().lower()

    if mode == "hash":
        return (lambda texts: [deterministic_local_embedding(t, target_dim, nonzero_fallback=True) for t in texts]), "hash", target_dim

    if mode == "transformers":
        last_exc: Exception | None = None
        embedder = None
        for local_only in (True, False):
            try:
                embedder = _get_or_load_embedder(mdl, local_files_only=local_only)
                break
            except ImportError as exc:
                last_exc = exc
                break
            except (OSError, RuntimeError, ValueError, AttributeError) as exc:
                last_exc = exc
        if embedder is None:
            raise RuntimeError(
                f"Không thể tải model embedding '{mdl}' qua transformers ({last_exc}). "
                "Hãy kiểm tra kết nối mạng/cache HuggingFace hoặc dùng `--embed-backend hash`."
            ) from last_exc
        return embedder.embed_passages, f"transformers:{mdl}", embedder.dim

    if mode == "auto":
        last_exc = None
        for local_only in (True, False):
            try:
                embedder = _get_or_load_embedder(mdl, local_files_only=local_only)
                return embedder.embed_passages, f"transformers:{mdl}", embedder.dim
            except ImportError as exc:
                last_exc = exc
                break
            except (OSError, RuntimeError, ValueError, AttributeError) as exc:
                last_exc = exc
        print(
            f"[CẢNH BÁO] Không tải được model ngữ nghĩa '{mdl}' ({last_exc}); "
            "đang lùi về vector hashing cục bộ (n-gram).",
            file=sys.stderr,
        )
        return (lambda texts: [deterministic_local_embedding(t, target_dim, nonzero_fallback=True) for t in texts]), "hash_fallback", target_dim

    raise ValueError(f"Unsupported embedding backend: {backend}")


def build_query_embedder(
    backend: str = "hash",
    model_name: str | None = None,
    dim: int | None = None,
) -> tuple[Callable[[str], list[float]], str]:
    """Khởi tạo hàm nhúng câu hỏi khớp với không gian vector của index đã lưu."""
    target_dim = int(dim or 384)
    mdl = model_name or "intfloat/multilingual-e5-small"
    raw_backend = (backend or "hash").strip()
    if raw_backend.lower().startswith("transformers:"):
        mdl = raw_backend.split(":", 1)[1].strip() or mdl
        mode = "transformers"
    else:
        mode = raw_backend.lower()

    if mode in {"hash", "hash_fallback"}:
        return (lambda q: deterministic_local_embedding(q, target_dim, nonzero_fallback=True)), mode

    if mode == "transformers":
        last_exc_q: Exception | None = None
        for local_only in (True, False):
            try:
                embedder = _get_or_load_embedder(mdl, local_files_only=local_only)
                _auto_register_router_embedder(embedder.embed_query)
                return embedder.embed_query, f"transformers:{mdl}"
            except ImportError as exc:
                last_exc_q = exc
                break
            except (OSError, RuntimeError, ValueError, AttributeError) as exc:
                last_exc_q = exc
        assert last_exc_q is not None
        raise last_exc_q

    if mode == "auto":
        last_exc_a: Exception | None = None
        for local_only in (True, False):
            try:
                embedder = _get_or_load_embedder(mdl, local_files_only=local_only)
                _auto_register_router_embedder(embedder.embed_query)
                return embedder.embed_query, f"transformers:{mdl}"
            except ImportError as exc:
                last_exc_a = exc
                break
            except (OSError, RuntimeError, ValueError, AttributeError) as exc:
                last_exc_a = exc
        print(
            f"[CẢNH BÁO] Không tải được model embedding '{mdl}' ({last_exc_a}); "
            "đang lùi về vector hashing cục bộ (n-gram).",
            file=sys.stderr,
        )
        return (lambda q: deterministic_local_embedding(q, target_dim, nonzero_fallback=True)), "hash_fallback"

    raise ValueError(f"Unsupported query embedding backend: {backend}")


def _auto_register_router_embedder(embed_fn: Callable[[str], list[float]]) -> None:
    """Đăng ký embedder E5 sống vào semantic_router singleton (chỉ gọi 1 chiều, an toàn vòng import)."""
    try:
        from wikicrop_kg.graph.semantic_router import register_default_embed_fn

        register_default_embed_fn(embed_fn)
    except ImportError:
        return


def register_shared_query_embedder(embed_fn: Callable[[str], list[float]] | None) -> None:
    """Đăng ký hoặc xóa hàm nhúng câu truy vấn dùng chung toàn ứng dụng cho semantic_router."""
    from wikicrop_kg.graph.semantic_router import register_default_embed_fn

    register_default_embed_fn(embed_fn)


def get_shared_query_embedder() -> Callable[[str], list[float]] | None:
    """Trả về hàm nhúng câu truy vấn đang dùng chung (None nếu chưa nạp E5)."""
    from wikicrop_kg.graph.semantic_router import get_default_embed_fn

    return get_default_embed_fn()
