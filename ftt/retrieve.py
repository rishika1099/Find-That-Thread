"""First-stage retrieval: BM25 and dense search over the asker's visible messages, fused with RRF."""
from __future__ import annotations

import math
import re
from collections import Counter

from .contracts import Hit, ParsedQuery
from .store import Store

_TOK = re.compile(r"[a-z0-9]+")


def stem(t: str) -> str:
    t = t.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(t) - len(suf) >= 3 and t.endswith(suf):
            t = t[: -len(suf)]
            break
    # "move", "moved" and "moving" should meet at "mov"
    return t[:-1] if len(t) >= 4 and t.endswith("e") else t


def stems(text: str) -> set[str]:
    return {stem(t) for t in _TOK.findall(text.lower())}


def rrf(ranked_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, doc in enumerate(lst):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return scores


class Retriever:
    def __init__(self, store: Store, mode: str = "hybrid", use_filters: bool = True, k: int = 100):
        assert mode in ("bm25", "dense", "hybrid")
        self.store, self.mode, self.use_filters, self.k = store, mode, use_filters, k
        self._df: Counter | None = None

    def idf(self, term: str) -> float:
        if self._df is None:
            self._df = Counter()
            for (text, container) in self.store.db.execute("select text, container from messages"):
                self._df.update(stems(f"{container} {text}"))
        n = len(self.store.ids)
        return math.log((n + 1) / (self._df.get(stem(term), 0) + 0.5))

    def dense_text(self, pq: ParsedQuery) -> str:
        return pq.raw  # sentence encoders are trained on natural sentences, not keyword bags

    MAX_COPIES = 2

    def _collapse(self, hits: list[Hit]) -> list[Hit]:
        """Keep at most MAX_COPIES hits per identical text. Recurring reminders and copy-forward
        boilerplate otherwise fill the rerank window and push one-off messages out of it."""
        seen: Counter = Counter()
        out = []
        for h in hits:
            key = " ".join(self.store.get(h.msg_id).text.lower().split())
            seen[key] += 1
            if seen[key] <= self.MAX_COPIES:
                out.append(h)
        return out

    def search(self, pq: ParsedQuery, extra_lists: list[list[str]] | None = None) -> list[Hit]:
        """extra_lists: more ranked msg_id lists to fuse, e.g. provenance of matching graph nodes."""
        lists, bm, dn = list(extra_lists or []), {}, {}
        if self.mode in ("bm25", "hybrid"):
            res = self.store.bm25(pq, pq.topic_terms, self.use_filters, self.k)
            bm = dict(res)
            lists.append([m for m, _ in res])
        if self.mode in ("dense", "hybrid"):
            res = self.store.dense(pq, self.dense_text(pq), self.use_filters, self.k)
            dn = dict(res)
            lists.append([m for m, _ in res])
        fused = rrf(lists)
        hits = [Hit(m, s, {"rrf": s, "bm25": bm.get(m, 0.0), "dense": dn.get(m, 0.0)}) for m, s in fused.items()]
        hits.sort(key=lambda h: -h.score)
        hits = self._collapse(hits)
        missing = [h.msg_id for h in hits if h.msg_id not in dn]
        if missing:  # dense similarity for BM25-only hits, used by the reranker as an absolute signal
            import numpy as np

            q = self.store.embedder.encode([self.dense_text(pq)])[0]
            sims = self.store.vecs[np.array([self.store.row[m] for m in missing])] @ q
            for h, s in zip([h for h in hits if h.msg_id not in dn], sims):
                h.parts["dense"] = float(s)
        return hits
