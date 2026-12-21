"""Local CPU Cross-Encoder reranker with lazy offline HuggingFace loading and deterministic fallback."""

from __future__ import annotations

import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from wikicrop_kg.retrieval.bm25 import fold_vi_ascii, tokenize_vi_bm25

_CODE_TOKEN_RE = re.compile(r"\b(?:[A-Za-zĐđ]{1,8}[-.]?\d+[A-Za-z0-9.-]*|\d+[A-Za-zĐđ]{1,6})\b")
_NEGATION_TOKENS = frozenset({"khong", "chua", "tranh", "cam", "nhiem", "khang", "nhay", "chiu"})
_REMEDY_QUERY_TOKENS = frozenset({"thuoc", "tri", "hoat", "chat", "phong", "tru", "phun", "dac"})
_REMEDY_DOC_TOKENS = frozenset({"thuoc", "tri", "hoat", "chat", "phong", "tru", "phun", "dac", "dung"})
_STOP_TOKENS = frozenset({
    "la", "va", "cua", "cho", "co", "o", "tai", "tren", "duoi", "voi", "nhu",
    "the", "nao", "gi", "cac", "nhung", "mot", "duoc", "bi", "trong", "den",
    "tu", "hay", "hoac", "thi", "ma", "do", "nay", "kia", "bao", "nhieu",
})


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

    # 2. Exact alphanumeric entity/code match (ST25, OM5451, 50EC...)
    q_codes = {re.sub(r"[-_.\s]+", "", fold_vi_ascii(c)) for c in _CODE_TOKEN_RE.findall(q_raw)}
    d_comp = re.sub(r"[-_.\s]+", "", fold_vi_ascii(d_raw))
    code_bonus = 0.0
    if q_codes:
        matched_codes = sum(1 for c in q_codes if c and c in d_comp)
        code_bonus = 0.45 * (matched_codes / len(q_codes))

    # 3. Contiguous bigram/phrase overlap bonus (accent-folded)
    q_f_seq = tokenize_vi_bm25(q_raw, folded=True)
    d_f_norm = " ".join(tokenize_vi_bm25(d_raw, folded=True))
    bigram_bonus = 0.0
    if len(q_f_seq) >= 2:
        bigrams = [f"{q_f_seq[i]} {q_f_seq[i + 1]}" for i in range(len(q_f_seq) - 1)]
        bg_hits = sum(1 for bg in bigrams if bg in d_f_norm)
        bigram_bonus = 0.25 * (bg_hits / len(bigrams))

    # 4. Negation / polarity alignment
    q_neg = q_folded_set & _NEGATION_TOKENS
    d_neg = d_folded & _NEGATION_TOKENS
    neg_bonus = 0.12 * (len(q_neg & d_neg) / max(1, len(q_neg))) if q_neg else 0.0

    # 5. Remedy / pesticide intent bonus when query asks for treatment
    remedy_bonus = 0.0
    if q_folded_set & _REMEDY_QUERY_TOKENS:
        remedy_hits = len(d_folded & _REMEDY_DOC_TOKENS)
        if remedy_hits > 0:
            remedy_bonus = min(0.25, 0.06 * remedy_hits)

    # 6. Small length normalization tie-breaker (prefer concise high-density docs on ties)
    density = folded_hit / (1.0 + 0.002 * len(d_raw))

    return 0.50 * accent_cov + 0.35 * folded_cov + code_bonus + bigram_bonus + neg_bonus + remedy_bonus + 0.05 * density


class LocalCrossEncoderReranker:
    """Cross-Encoder reranker cục bộ CPU: chỉ tải model `transformers` nếu được chỉ định & có sẵn local."""

    def __init__(self, model_name: str | None = None, timeout_s: float = 3.0) -> None:
        self.model_name = (model_name or "").strip() or None
        self.timeout_s = max(0.1, float(timeout_s))
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_attempted = False
        self._load_error = ""
        self.backend_name = "deterministic_fallback"

    @property
    def is_neural_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _try_lazy_load(self) -> bool:
        if not self.model_name:
            return False
        if self.is_neural_loaded:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                local_files_only=True,
            )
            model.eval()
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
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
            with torch.no_grad():
                logits = self._model(**enc).logits
            if logits.ndim == 2 and logits.shape[1] == 1:
                scores = logits.squeeze(-1).tolist()
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                probs = torch.softmax(logits, dim=-1)[:, -1].tolist()
                scores = probs
            else:
                scores = logits.view(-1).tolist()
            return [float(s) for s in scores]

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(_infer)
                return fut.result(timeout=self.timeout_s)
        except (FuturesTimeoutError, ImportError, OSError, RuntimeError, ValueError, TypeError):
            return None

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
