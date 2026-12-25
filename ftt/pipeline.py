"""The question-to-answer pipeline, configurable so each stage can be ablated."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

from . import rerank as rerank_mod
from .answer import ClaudeAnswerer, ExtractiveAnswerer, Verifier, abstain_reason
from .contracts import Answer, GraphProvider, Hit, NullGraph, ParsedQuery, PersonMention
from .expand import Expander
from .query import QueryParser
from .retrieve import Retriever
from .store import Store

NAME_MARGIN = 0.25  # absolute-score gap needed to pick one candidate without asking


@dataclass
class Config:
    name: str = "full"
    mode: str = "hybrid"  # bm25, dense, hybrid
    rerank: str = "features"  # none, features, cross
    use_filters: bool = True  # people/time/app filters and name resolution
    expand: bool = True  # thread, cross-app and graph evidence completion
    answerer: str = "extractive"  # extractive, claude
    evidence_k: int = 10


ABLATIONS = [
    Config("BM25 only", "bm25", "none", False, False),
    Config("Embeddings only", "dense", "none", False, False),
    Config("Hybrid (RRF)", "hybrid", "none", False, False),
    Config("+ reranker", "hybrid", "features", False, False),
    Config("+ filters and name resolution", "hybrid", "features", True, False),
    Config("+ evidence expansion (full)", "hybrid", "features", True, True),
]


@dataclass
class Trace:
    parsed: ParsedQuery
    timings: dict[str, float] = field(default_factory=dict)
    name_scores: dict[str, dict[str, float]] = field(default_factory=dict)


class Engine:
    def __init__(self, store: Store, config: Config | None = None, graph: GraphProvider | None = None, memory: bool = True):
        self.store = store
        self.config = config or Config()
        self.memory = memory
        self.parser = QueryParser(store.people, store.now)
        self.retriever = Retriever(store, self.config.mode, self.config.use_filters)
        self.reranker = rerank_mod.make(self.config.rerank, self.retriever)
        self.graph = graph or NullGraph()
        self.expander = Expander(store, self.graph)
        self.answerer = ClaudeAnswerer(store) if self.config.answerer == "claude" else ExtractiveAnswerer(store)
        self.verifier = Verifier(store)
        self._allowed: dict[str, set[str]] = {}

    def allowed(self, asker: str) -> set[str]:
        if asker not in self._allowed:
            self._allowed[asker] = self.store.allowed(asker)
        return self._allowed[asker]

    def graph_lists(self, pq: ParsedQuery) -> list[list[str]]:
        """Messages behind the graph nodes that match the question, as one more list for fusion.
        Only messages the asker may see are kept, whatever the provider returns."""
        allowed = self.allowed(pq.asker)
        nodes = self.graph.search_nodes(pq, allowed, 20) if self.config.expand else []
        ids = [m for node, _ in nodes for m in node.msg_ids if m in allowed]
        return [list(dict.fromkeys(ids))] if ids else []

    def rank(self, pq: ParsedQuery) -> list[Hit]:
        ranked = self.reranker.rerank(pq, self.retriever.search(pq, self.graph_lists(pq)))
        if self.config.expand and ranked:
            extra = self.expander.expand(pq, ranked, self.allowed(pq.asker))
            for h in extra:
                f = self.reranker.features(pq, h, 0.0)
                h.parts.update(f, abs=self.reranker.absolute(f))
            ranked = sorted(ranked[: self.config.evidence_k] + extra, key=lambda h: -h.score)
        return ranked[: self.config.evidence_k]

    def _resolve(self, pq: ParsedQuery, mention: PersonMention, trace: Trace) -> None:
        scores = {}
        for cand in mention.candidates:
            trial = copy.deepcopy(pq)
            next(m for m in trial.mentions if m.surface == mention.surface).resolved = cand
            hits = self.reranker.rerank(trial, self.retriever.search(trial))[:20]
            scores[cand] = max((h.parts.get("abs", h.score) for h in hits), default=0.0)
        trace.name_scores[mention.surface] = scores
        ranked = sorted(scores, key=lambda c: -scores[c])
        if len(ranked) == 1 or scores[ranked[0]] - scores[ranked[1]] >= NAME_MARGIN:
            mention.resolved, mention.how = ranked[0], "retrieval_margin"

    def ask(self, question: str, asker: str, choices: dict[str, str] | None = None) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        pq = self.parser.parse(question, asker)
        trace = Trace(pq)
        for m in pq.mentions:
            if m.resolved:
                continue
            if choices and m.surface in choices and choices[m.surface] in m.candidates:
                m.resolved, m.how = choices[m.surface], "user_choice"
                if self.memory:
                    self.store.remember_alias(asker, m.surface, m.resolved, pq.topic_terms)
            elif self.memory and (r := self.store.recall_alias(asker, m.surface, pq.topic_terms)) in m.candidates:
                m.resolved, m.how = r, "memory"
            elif self.config.use_filters:
                self._resolve(pq, m, trace)
            if not m.resolved and self.config.use_filters:
                names = " or ".join(f"{self.store.name(c)} ({self.store.people[c].org})" for c in m.candidates)
                trace.timings["total"] = time.perf_counter() - t0
                return Answer("clarify", f"Which {m.surface.title()} do you mean: {names}?", clarify=m), trace

        t1 = time.perf_counter()
        evidence = self.rank(pq)
        trace.timings["retrieve"] = time.perf_counter() - t1
        reason = abstain_reason(pq, evidence, self.store.embedder.name)
        if reason:
            ans = Answer("abstain", "I couldn't find a message that answers this.", [], evidence, notes=[reason])
        else:
            ans = self.verifier.check(pq, self.answerer.answer(pq, evidence), self.allowed(asker))
        ans.notes = [f'"{m.surface}" = {self.store.name(m.resolved)} ({m.how})' for m in pq.mentions if m.resolved] + ans.notes
        trace.timings["total"] = time.perf_counter() - t0
        if self.memory:
            self.store.log_query(asker, question, ans.status, [c.msg_id for c in ans.citations])
        return ans, trace
