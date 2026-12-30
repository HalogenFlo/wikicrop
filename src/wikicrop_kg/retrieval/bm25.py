"""Pure-Python Vietnamese BM25+ retriever (accent-aware + accent-folded bonus)."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Any

from wikicrop_kg.local_ai.vi_input_norm import normalize_vi_tone_placement

# Exclude multiplication/division symbols (U+00D7 ×, U+00F7 ÷) inside the Latin-1 range
_TOKEN_RE = re.compile(
    r"(?:[^\W_×÷]+(?:[-./,][^\W_×÷]+)*)",
    re.UNICODE,
)


def fold_vi_ascii(text: str) -> str:
    """Chuyển tiếng Việt sang chữ thường không dấu (giữ `đ` -> `d`)."""
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn").lower()


def tokenize_vi_bm25(text: str, *, folded: bool = False) -> list[str]:
    """Tách token cho BM25+ tiếng Việt, giữ nguyên mã giống/mã thuốc (`st25`, `k84-200`, `2,4-d`, `50ec`)."""
    if folded:
        raw = fold_vi_ascii(text)
    else:
        raw = normalize_vi_tone_placement(unicodedata.normalize("NFC", (text or "")).lower())
    tokens: list[str] = []
    raw_seq: list[str] = []
    for m in _TOKEN_RE.finditer(raw):
        tok = m.group(0).strip(".-/,")
        if not tok:
            continue
        raw_seq.append(tok)
        tokens.append(tok)
        if "," in tok and re.search(r"\d,\d", tok):
            dot_tok = tok.replace(",", ".")
            tokens.append(dot_tok)
            if "-" in tok:
                tokens.append(re.sub(r"[-.,/]+", "", tok))
        if "-" in tok or "." in tok or "/" in tok:
            parts = [p for p in re.split(r"[-./,]+", tok) if p]
            has_code_mix = any(p.isdigit() for p in parts) and any(p.isalpha() for p in parts)
            for part in parts:
                if len(part) >= 2 or (has_code_mix and len(part) == 1):
                    tokens.append(part)
    # Emit joined alphanumeric code tokens for spaced codes (e.g. "OM 5451" -> "om5451", "50 EC" -> "50ec")
    for idx in range(len(raw_seq) - 1):
        a, b = raw_seq[idx], raw_seq[idx + 1]
        if a.isascii() and b.isascii() and (
            (a.isalpha() and 1 <= len(a) <= 5 and b[:1].isdigit())
            or (a.isdigit() and 1 <= len(a) <= 4 and b.isalpha() and 1 <= len(b) <= 4)
        ):
            tokens.append(a + b)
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

        self.postings: dict[str, list[tuple[int, int]]] = {}
        for doc_idx, tf in enumerate(self.doc_freqs):
            for term, cnt in tf.items():
                self.postings.setdefault(term, []).append((doc_idx, cnt))
        self.norm_lens: list[float] = [
            self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for dl in self.doc_lens
        ]
        self.idf: dict[str, float] = {
            term: math.log((self.n_docs + 1.0) / float(len(plist)))
            for term, plist in self.postings.items()
        }

    def score(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.n_docs
        if not query_tokens or self.n_docs == 0:
            return scores
        k1 = self.k1
        k1_plus_1 = k1 + 1.0
        delta = self.delta
        norm_lens = self.norm_lens
        postings = self.postings
        idf_map = self.idf

        for term in dict.fromkeys(query_tokens):
            plist = postings.get(term)
            if not plist:
                continue
            idf = idf_map.get(term, 0.0)
            if idf == 0.0:
                continue
            for doc_idx, tf in plist:
                scores[doc_idx] += idf * (((tf * k1_plus_1) / (tf + norm_lens[doc_idx])) + delta)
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
        order = sorted(
            (idx for idx in range(len(self.docs)) if scores[idx] > 0.0),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:top_k]
        results: list[dict[str, Any]] = []
        for idx in order:
            item = dict(self.docs[idx])
            item["score"] = round(scores[idx], 6)
            results.append(item)
        return results
