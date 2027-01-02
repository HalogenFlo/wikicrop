"""Local CPU Cross-Encoder reranker with lazy offline HuggingFace loading and deterministic fallback."""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon
from wikicrop_kg.retrieval.bm25 import fold_vi_ascii, tokenize_vi_bm25

_CODE_TOKEN_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹĐđ0-9])(?:\d+[,.]\d+-[A-Za-z0-9]+|[A-Za-zĐđ]{1,6}[-.\s]?\d{1,5}[A-Za-z0-9.-]*|\d{1,5}[A-Za-zĐđ]{1,4})(?![A-Za-zÀ-ỹĐđ0-9])"
)
_LEX_ALL = load_vi_normalization_lexicon()
_CE_LEX = (_LEX_ALL.get("cross_encoder_tokens") or {})
_NEGATION_TOKENS = frozenset(str(x) for x in (_CE_LEX.get("negation_tokens") or ()))
_NEGATION_ACCENTED = frozenset(str(x) for x in (_LEX_ALL.get("cross_encoder_negation_accented") or ()))
_STOP_TOKENS = frozenset(str(x) for x in (_CE_LEX.get("stop_tokens") or ()))


def _extract_codes_set(text: str) -> set[str]:
    out: set[str] = set()
    for raw_c in _CODE_TOKEN_RE.findall(text or ""):
        comp = re.sub(r"[-_.,\s]+", "", fold_vi_ascii(raw_c))
        if len(comp) >= 2 and any(ch.isdigit() for ch in comp) and any(ch.isalpha() for ch in comp):
            out.add(comp)
    return out


def _extract_doc_text(doc: Any, text_key: str) -> str:
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        return str(
            doc.get(text_key)
            or doc.get("text")
            or doc.get("clean_text")
            or doc.get("summary")
            or doc.get("title")
            or ""
        )
    return str(doc or "")


def _score_pair_deterministic(query: str, text: str) -> float:
    """Chấm điểm tất định (offline) giữa cặp `(query, doc)` cho CPU không cần mạng."""
    q_raw = (query or "").strip()
    d_raw = (text or "").strip()
    if not q_raw or not d_raw:
        return 0.0

    q_accent = [t for t in tokenize_vi_bm25(q_raw, folded=False) if fold_vi_ascii(t) not in _STOP_TOKENS]
    d_accent = set(tokenize_vi_bm25(d_raw, folded=False))
    q_folded = [t for t in tokenize_vi_bm25(q_raw, folded=True) if t not in _STOP_TOKENS]
    d_folded = set(tokenize_vi_bm25(d_raw, folded=True))

    if not q_folded:
        q_folded = tokenize_vi_bm25(q_raw, folded=True)
    if not q_accent:
        q_accent = tokenize_vi_bm25(q_raw, folded=False)

    q_accent_set = set(q_accent)
    q_folded_set = set(q_folded)

    # 1. Lexical overlap (accent-aware weighted higher than folded)
    accent_hit = len(q_accent_set & d_accent)
    folded_hit = len(q_folded_set & d_folded)
    accent_cov = accent_hit / max(1, len(q_accent_set))
    folded_cov = folded_hit / max(1, len(q_folded_set))

    # 2. Exact boundary-bounded alphanumeric entity/code match (ST25, OM 5451, 2,4-D, 50EC...)
    q_codes = _extract_codes_set(q_raw)
    code_bonus = 0.0
    if q_codes:
        d_codes = _extract_codes_set(d_raw)
        matched_codes = len(q_codes & d_codes)
        code_bonus = 0.45 * (matched_codes / len(q_codes))

    # 3. Exact token bigram overlap bonus (accent-folded)
    q_f_seq = tokenize_vi_bm25(q_raw, folded=True)
    d_f_seq = tokenize_vi_bm25(d_raw, folded=True)
    bigram_bonus = 0.0
    if len(q_f_seq) >= 2 and len(d_f_seq) >= 2:
        q_bigrams = {(q_f_seq[i], q_f_seq[i + 1]) for i in range(len(q_f_seq) - 1)}
        d_bigrams = {(d_f_seq[i], d_f_seq[i + 1]) for i in range(len(d_f_seq) - 1)}
        bg_hits = len(q_bigrams & d_bigrams)
        bigram_bonus = 0.25 * (bg_hits / max(1, len(q_bigrams)))

    # 4. Negation / polarity alignment (accent-aware when diacritics exist)
    q_has_acc = any(ord(ch) > 127 for ch in q_raw)
    if q_has_acc and _NEGATION_ACCENTED:
        q_neg = q_accent_set & _NEGATION_ACCENTED
        d_neg = d_accent & _NEGATION_ACCENTED
    else:
        q_neg = q_folded_set & _NEGATION_TOKENS
        d_neg = d_folded & _NEGATION_TOKENS
    neg_bonus = 0.12 * (len(q_neg & d_neg) / max(1, len(q_neg))) if q_neg else 0.0

    # 5. Small length normalization tie-breaker (prefer concise high-density docs on ties)
    density = folded_hit / (1.0 + 0.002 * len(d_raw))

    return 0.50 * accent_cov + 0.35 * folded_cov + code_bonus + bigram_bonus + neg_bonus + 0.05 * density


class LocalCrossEncoderReranker:
    """Cross-Encoder reranker cục bộ CPU: chỉ tải model `transformers` nếu được chỉ định & có sẵn local."""

    def __init__(self, model_name: str | None = None, timeout_s: float = 3.0) -> None:
        self.model_name = (model_name or "").strip() or None
        self.timeout_s = max(0.1, float(timeout_s))
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._predict_lock = threading.RLock()
        self._pool_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._inflight_future: Future[list[float]] | None = None
        self._closed = False
        self._load_attempted = False
        self._load_error = ""
        self.backend_name = "deterministic_fallback"

    def close(self) -> None:
        """Shut down the reusable neural inference executor cleanly."""
        with self._pool_lock:
            self._closed = True
            executor = self._executor
            inflight = self._inflight_future
            self._executor = None
            self._inflight_future = None
        if executor is not None:
            should_wait = inflight is None or inflight.done()
            executor.shutdown(wait=should_wait, cancel_futures=True)

    @property
    def is_neural_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _try_lazy_load(self) -> bool:
        if not self.model_name:
            return False
        if self.is_neural_loaded:
            return True
        with self._load_lock:
            if self.is_neural_loaded:
                return True
            if self._load_attempted:
                return False
            self._load_attempted = True
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name,
                    local_files_only=True,
                )
                model.eval()
                self._tokenizer = tokenizer
                self._model = model
                self.backend_name = "transformers_cross_encoder"
                return True
            except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                self._tokenizer = None
                self._model = None
                self.backend_name = "deterministic_fallback"
                return False

    def _score_neural(self, query: str, texts: list[str]) -> list[float] | None:
        if not self._try_lazy_load():
            return None

        def _infer() -> list[float]:
            import torch

            pairs = [(query, t) for t in texts]
            enc = self._tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with self._predict_lock, torch.no_grad():
                logits = self._model(**enc).logits
            if logits.ndim == 2 and logits.shape[1] == 1:
                scores = logits.squeeze(-1).tolist()
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                pos_idx = logits.shape[1] - 1
                id2label = getattr(getattr(self._model, "config", None), "id2label", None)
                if isinstance(id2label, dict):
                    for k_i, lbl_v in id2label.items():
                        lbl_s = str(lbl_v or "").lower()
                        if any(tag in lbl_s for tag in ("entail", "relevant", "positive")):
                            pos_idx = int(k_i)
                            break
                probs = torch.softmax(logits, dim=-1)[:, pos_idx].tolist()
                scores = probs
            else:
                scores = logits.view(-1).tolist()
            return [float(s) for s in scores]

        with self._pool_lock:
            if self._closed:
                return None
            if self._inflight_future is not None and not self._inflight_future.done():
                return None
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="cross_encoder",
                )
            try:
                fut = self._executor.submit(_infer)
            except RuntimeError:
                return None
            self._inflight_future = fut

        try:
            return fut.result(timeout=self.timeout_s)
        except (FuturesTimeoutError, ImportError, OSError, RuntimeError, ValueError, TypeError):
            fut.cancel()
            return None
        finally:
            if fut.done():
                with self._pool_lock:
                    if self._inflight_future is fut:
                        self._inflight_future = None

    def rerank(
        self,
        query: str,
        docs: Sequence[dict[str, Any]],
        top_k: int | None = None,
        *,
        text_key: str = "text",
    ) -> list[dict[str, Any]]:
        if not docs:
            return []
        texts = [_extract_doc_text(d, text_key) for d in docs]
        scores = self._score_neural(query, texts)
        if scores is None or len(scores) != len(docs):
            scores = [_score_pair_deterministic(query, t) for t in texts]

        order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
        if top_k is not None:
            order = order[: max(0, int(top_k))]

        out: list[dict[str, Any]] = []
        for idx in order:
            item = dict(docs[idx]) if isinstance(docs[idx], dict) else {"id": str(idx), "text": str(docs[idx])}
            item["rerank_score"] = round(float(scores[idx]), 6)
            out.append(item)
        return out
