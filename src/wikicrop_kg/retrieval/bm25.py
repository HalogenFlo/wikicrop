"""Pure-Python Vietnamese BM25+ retriever (accent-aware + accent-folded bonus)."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-zÀ-ỹĐđ0-9]+(?:[-./][A-Za-zÀ-ỹĐđ0-9]+)*", re.UNICODE)


def fold_vi_ascii(text: str) -> str:
    """Chuyển tiếng Việt sang chữ thường không dấu (giữ `đ` -> `d`)."""
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn").lower()


def tokenize_vi_bm25(text: str, *, folded: bool = False) -> list[str]:
    """Tách token cho BM25+ tiếng Việt, giữ nguyên mã giống/mã thuốc (`st25`, `k84-200`, `50ec`)."""
    raw = fold_vi_ascii(text) if folded else unicodedata.normalize("NFC", (text or "")).lower()
    tokens: list[str] = []
    for m in _TOKEN_RE.finditer(raw):
        tok = m.group(0).strip(".-/")
        if not tok:
            continue
        tokens.append(tok)
        if "-" in tok or "." in tok or "/" in tok:
            for part in re.split(r"[-./]+", tok):
                if len(part) >= 2:
                    tokens.append(part)
    return tokens


def _extract_doc_text(doc: Any) -> str:
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        return str(
            doc.get("text")
            or doc.get("clean_text")
            or doc.get("summary")
            or doc.get("title")
            or ""
        )
    return str(doc or "")


class _BM25PlusIndex:
    """Chỉ mục BM25+ gọn nhẹ dùng nội bộ cho cả luồng có dấu và không dấu."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float, b: float, delta: float) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.delta = float(delta)
        self.n_docs = len(tokenized_docs)
        self.doc_freqs: list[Counter[str]] = [Counter(toks) for toks in tokenized_docs]
        self.doc_lens: list[int] = [len(toks) for toks in tokenized_docs]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs > 0 else 1.0
        if self.avgdl <= 0.0:
            self.avgdl = 1.0

        df: Counter[str] = Counter()
        for tf in self.doc_freqs:
            for term in tf:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log((self.n_docs + 1.0) / float(freq))
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.n_docs
        if not query_tokens or self.n_docs == 0:
            return scores
        k1 = self.k1
        b = self.b
        delta = self.delta
        avgdl = self.avgdl
        unique_q = list(dict.fromkeys(query_tokens))

        for i in range(self.n_docs):
            tf_map = self.doc_freqs[i]
            dl = self.doc_lens[i]
            norm_len = k1 * (1.0 - b + b * (dl / avgdl))
            total = 0.0
            for term in unique_q:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                idf = self.idf.get(term, 0.0)
                total += idf * (((tf * (k1 + 1.0)) / (tf + norm_len)) + delta)
            scores[i] = total
        return scores


class VietnameseBM25Plus:
    """BM25+ thuần Python cho tiếng Việt: kết hợp khớp có dấu chính xác + thưởng khớp không dấu."""

    def __init__(
        self,
        docs: Sequence[dict[str, Any] | str],
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 1.0,
        folded_weight: float = 0.35,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.delta = float(delta)
        self.folded_weight = float(folded_weight)
        self.docs: list[dict[str, Any]] = [
            dict(d) if isinstance(d, dict) else {"id": str(i), "text": str(d)}
            for i, d in enumerate(docs)
        ]
        accent_toks = [tokenize_vi_bm25(_extract_doc_text(d), folded=False) for d in self.docs]
        folded_toks = [tokenize_vi_bm25(_extract_doc_text(d), folded=True) for d in self.docs]
        self._accent_idx = _BM25PlusIndex(accent_toks, self.k1, self.b, self.delta)
        self._folded_idx = _BM25PlusIndex(folded_toks, self.k1, self.b, self.delta)

    def score(self, query: str) -> list[float]:
        q_accent = tokenize_vi_bm25(query, folded=False)
        q_folded = tokenize_vi_bm25(query, folded=True)
        s_accent = self._accent_idx.score(q_accent)
        s_folded = self._folded_idx.score(q_folded)
        return [a + self.folded_weight * f for a, f in zip(s_accent, s_folded, strict=True)]

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if not self.docs or top_k <= 0:
            return []
        scores = self.score(query)
        order = sorted(range(len(self.docs)), key=lambda idx: scores[idx], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for idx in order:
            item = dict(self.docs[idx])
            item["score"] = round(scores[idx], 6)
            results.append(item)
        return results
