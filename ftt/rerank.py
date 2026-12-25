"""Second-stage scoring.

FeatureReranker produces an absolute score (comparable across queries, which name resolution
needs) from thread-window term coverage, decision language, values, and dense similarity.
CrossEncoderReranker is used instead when a cross-encoder model is in the local HF cache.
"""
from __future__ import annotations

import re

from .contracts import Hit, ParsedQuery
from .retrieve import Retriever, stem, stems

DECISION = re.compile(
    r"\b(lock|locked|let's go with|go with|going with|confirm|confirmed|confirming|agreed|agree|approved|final|"
    r"works for me|it is|decided|moving|moved|settled|done|sign(ed)? off)\b", re.I)
VALUE = re.compile(
    r"\$?\b\d+(\.\d+)?\s?[mk]\b|\$\d|\b\d+(\.\d+)?\b|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.? \d{1,2}\b|"
    r"\b\d{1,2}(st|nd|rd|th)\b", re.I)
WINDOW = 2  # previous messages in the thread that count toward a message's coverage


class FeatureReranker:
    name = "features"
    weights = {"coverage": 1.2, "decision": 0.35, "value": 0.25, "author": 0.3, "dense": 0.6, "rrf": 0.3}

    def __init__(self, retriever: Retriever):
        self.r = retriever
        self.store = retriever.store

    def window_text(self, msg_id: str, asker: str) -> str:
        m = self.store.get(msg_id)
        ctx = " ".join(x.text for x in self.store.context(msg_id, asker, before=WINDOW) if x.msg_id != msg_id)
        return f"{m.container} {ctx} {m.text}"

    def coverage(self, pq: ParsedQuery, text: str) -> float:
        if not pq.topic_terms:
            return 0.0
        have = stems(text)
        total = sum(self.r.idf(t) for t in pq.topic_terms)
        got = sum(self.r.idf(t) for t in pq.topic_terms if stem(t) in have)
        return got / total if total else 0.0

    def features(self, pq: ParsedQuery, h: Hit, top_rrf: float) -> dict[str, float]:
        m = self.store.get(h.msg_id)
        value_wanted = pq.intent in ("what_value", "when", "earliest")
        return {
            "coverage": self.coverage(pq, self.window_text(h.msg_id, pq.asker)),
            "decision": 1.0 if DECISION.search(m.text) else 0.0,
            "value": 1.0 if value_wanted and VALUE.search(m.text) else 0.0,
            # a named person's own words beat messages that merely reached them
            "author": 1.0 if m.author_id in pq.people() else 0.0,
            "dense": max(0.0, h.parts.get("dense", 0.0)),
            "rrf": h.parts.get("rrf", h.score) / top_rrf if top_rrf else 0.0,
        }

    def absolute(self, f: dict[str, float]) -> float:
        return sum(self.weights[k] * f[k] for k in ("coverage", "decision", "value", "author", "dense"))

    def rerank(self, pq: ParsedQuery, hits: list[Hit], k: int = 50) -> list[Hit]:
        hits = hits[:k]
        top = max((h.parts.get("rrf", h.score) for h in hits), default=0.0)
        out = []
        for h in hits:
            f = self.features(pq, h, top)
            out.append(Hit(h.msg_id, self.absolute(f) + self.weights["rrf"] * f["rrf"], {**h.parts, **f, "abs": self.absolute(f)}, h.via))
        out.sort(key=lambda x: -x.score)
        return out


class NoRerank(FeatureReranker):
    """Keeps first-stage order but still computes the features the answer stage reads."""

    name = "none"

    def rerank(self, pq, hits, k=50):
        top = max((h.parts.get("rrf", h.score) for h in hits[:k]), default=0.0)
        out = []
        for h in hits[:k]:
            f = self.features(pq, h, top)
            out.append(Hit(h.msg_id, h.score, {**h.parts, **f, "abs": self.absolute(f)}, h.via))
        return out


class CrossEncoderReranker(FeatureReranker):
    name = "cross"
    model_id = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, retriever: Retriever):
        super().__init__(retriever)
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(self.model_id, local_files_only=True, device="cpu")

    def rerank(self, pq, hits, k=50):
        base = NoRerank.rerank(self, pq, hits, k)
        if not base:
            return base
        pairs = [(pq.raw, self.window_text(h.msg_id, pq.asker)) for h in base]
        ce = self.model.predict(pairs, show_progress_bar=False)
        for h, s in zip(base, ce):
            h.parts["cross"] = float(s)
            h.score = float(s) + self.weights["decision"] * h.parts["decision"]
        base.sort(key=lambda x: -x.score)
        return base


def make(kind: str, retriever: Retriever):
    if kind == "none":
        return NoRerank(retriever)
    if kind == "cross":
        return CrossEncoderReranker(retriever)
    return FeatureReranker(retriever)
