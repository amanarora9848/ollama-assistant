"""Pluggable retrieval.

Add a new strategy by subclassing :class:`Retriever` and registering it in
:data:`RETRIEVERS`. The agent only ever calls ``search()``.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .indexer import Chunk, FolderIndex

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "for", "on",
    "with", "this", "that", "as", "be", "are", "was", "how", "what", "why",
    "do", "does", "did", "can", "you", "i", "me", "my", "we", "please", "there",
    "if", "then", "so", "at", "by", "from", "not", "но", "все",
}


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def split_identifiers(tokens: Sequence[str]) -> List[str]:
    """``parseUserConfig`` -> also ``parse``, ``user``, ``config``."""
    out: List[str] = []
    for t in tokens:
        out.append(t)
        parts = [p for p in re.split(r"_+", t) if p]
        camel = []
        for p in parts:
            camel.extend(re.findall(r"[a-z0-9]+|[A-Z][a-z0-9]*", p))
        out.extend(c.lower() for c in camel if len(c) > 2 and c.lower() != t)
    return out


class Retriever:
    name = "base"

    def fit(self, index: FolderIndex) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def search(self, query: str, k: int = 8) -> List[Tuple[Chunk, float]]:  # pragma: no cover
        raise NotImplementedError


class KeywordRetriever(Retriever):
    """BM25 over chunks, with a small bonus for filename matches.

    Pure stdlib, instant on folders of a few thousand files, and it never
    needs a second model loaded.
    """

    name = "keyword"

    def __init__(self, k1: float = 1.4, b: float = 0.72) -> None:
        self.k1, self.b = k1, b
        self.chunks: List[Chunk] = []
        self._tf: List[Counter] = []
        self._len: List[int] = []
        self._df: Counter = Counter()
        self._avg_len: float = 1.0
        self._n: int = 0

    def fit(self, index: FolderIndex) -> None:
        self.chunks = list(index.chunks)
        self._tf, self._len, self._df = [], [], Counter()
        for chunk in self.chunks:
            toks = split_identifiers(tokenize(chunk.text)) + split_identifiers(
                tokenize(chunk.relpath.replace("/", " ").replace(".", " "))
            )
            tf = Counter(toks)
            self._tf.append(tf)
            self._len.append(max(1, len(toks)))
            self._df.update(tf.keys())
        self._n = len(self.chunks)
        self._avg_len = (sum(self._len) / self._n) if self._n else 1.0

    def search(self, query: str, k: int = 8) -> List[Tuple[Chunk, float]]:
        if not self._n:
            return []
        q_raw = [t for t in split_identifiers(tokenize(query)) if t not in STOPWORDS]
        if not q_raw:
            return []
        q_terms = Counter(q_raw)
        idf = {
            t: math.log(1 + (self._n - self._df.get(t, 0) + 0.5) / (self._df.get(t, 0) + 0.5))
            for t in q_terms
        }
        scored: List[Tuple[Chunk, float]] = []
        for i, chunk in enumerate(self.chunks):
            tf, dl = self._tf[i], self._len[i]
            score = 0.0
            for term, qn in q_terms.items():
                f = tf.get(term, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / self._avg_len)
                score += idf[term] * (f * (self.k1 + 1) / denom) * (1 + 0.2 * (qn - 1))
            if score <= 0:
                continue
            lower_path = chunk.relpath.lower()
            for term in q_terms:
                if len(term) > 3 and term in lower_path:
                    score *= 1.15
            scored.append((chunk, score))
        scored.sort(key=lambda x: (-x[1], x[0].relpath, x[0].start_line))
        return scored[:k]


class EmbeddingRetriever(Retriever):
    """Semantic search via an Ollama embedding model (e.g. ``nomic-embed-text``).

    Optional: only used when ``--embed-model`` is set or ``/embed`` is run.
    Falls back to keyword scoring if embedding fails.
    """

    name = "embedding"

    def __init__(self, client, model: str, batch_size: int = 32) -> None:
        self.client = client
        self.model = model
        self.batch_size = batch_size
        self.chunks: List[Chunk] = []
        self.vectors: List[List[float]] = []
        self._fallback = KeywordRetriever()

    def fit(self, index: FolderIndex, progress=None) -> None:
        self._fallback.fit(index)
        self.chunks, self.vectors = [], []
        pending = list(index.chunks)
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            texts = [f"{c.relpath}\n{c.text}"[:4000] for c in batch]
            try:
                vecs = self.client.embed(self.model, texts)
            except Exception:  # noqa: BLE001 - degrade, never crash the session
                self.vectors = []
                return
            for chunk, vec in zip(batch, vecs):
                self.chunks.append(chunk)
                self.vectors.append(_normalize(vec))
            if progress:
                progress(min(start + self.batch_size, len(pending)), len(pending))

    def search(self, query: str, k: int = 8) -> List[Tuple[Chunk, float]]:
        if not self.vectors:
            return self._fallback.search(query, k)
        try:
            qv = _normalize(self.client.embed(self.model, [query])[0])
        except Exception:  # noqa: BLE001
            return self._fallback.search(query, k)
        sims = [(self.chunks[i], _dot(qv, v)) for i, v in enumerate(self.vectors)]
        sims.sort(key=lambda x: -x[1])
        # blend in keyword hits so exact identifiers are never lost
        merged: Dict[str, Tuple[Chunk, float]] = {
            c.label: (c, s) for c, s in sims[: k * 2]
        }
        for c, s in self._fallback.search(query, k):
            prev = merged.get(c.label)
            boost = 0.35 * min(1.0, s / 10.0)
            merged[c.label] = (c, (prev[1] if prev else 0.0) + boost)
        out = sorted(merged.values(), key=lambda x: -x[1])
        return out[:k]


def _normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


RETRIEVERS = {"keyword": KeywordRetriever, "embedding": EmbeddingRetriever}


def format_context(results: List[Tuple[Chunk, float]], max_chars: int = 12_000) -> str:
    """Render retrieved chunks as a fenced context block for the prompt."""
    if not results:
        return ""
    parts, total = [], 0
    for chunk, score in results:
        block = f"--- {chunk.label} (score {score:.2f}) ---\n{chunk.text}\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n".join(parts)
