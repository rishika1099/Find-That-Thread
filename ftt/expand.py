"""Evidence completion: pull in the rest of a decision that spans a thread or another app.

A Slack proposal and the email that confirms it rarely share enough words for both to rank in the
top few. Three expansion paths, all restricted to what the asker can see:
  thread     the messages around a hit in the same thread
  cross_app  messages in another app, within a few days, among the same people, sharing a value or term
  graph      edges from the Part A graph provider
"""
from __future__ import annotations

import re

from .contracts import GraphProvider, Hit, NullGraph, ParsedQuery
from .retrieve import stems
from .store import Store

VALUE_TOKENS = re.compile(r"\$?\d+(?:\.\d+)?[mk]?|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]* \d{1,2}\b", re.I)


def values(text: str) -> set[str]:
    return {v.lower().lstrip("$").rstrip("mk") for v in VALUE_TOKENS.findall(text)}


class Expander:
    def __init__(self, store: Store, graph: GraphProvider | None = None, seeds: int = 4, days: float = 3.0):
        self.store, self.graph, self.seeds, self.days = store, graph or NullGraph(), seeds, days

    def expand(self, pq: ParsedQuery, hits: list[Hit], allowed: set[str]) -> list[Hit]:
        have = {h.msg_id for h in hits}
        topic = {t for t in stems(" ".join(pq.topic_terms))}
        added: list[Hit] = []

        def add(msg_id: str, score: float, via: str):
            if msg_id in have or msg_id not in allowed:
                return
            have.add(msg_id)
            added.append(Hit(msg_id, score, {"from": score}, via))

        for h in hits[: self.seeds]:
            if h.parts.get("coverage", 1.0) == 0.0:
                continue
            m = self.store.get(h.msg_id)
            # expansions sit just below the hit that pulled them in, so they survive the evidence cutoff
            for x in self.store.context(m.msg_id, pq.asker, before=2, after=2):
                add(x.msg_id, h.score * 0.99, "thread")

            people = [p for p in m.participants if p in (pq.people() or m.participants)][:3]
            seed_vals = values(m.text)
            seed_terms = stems(f"{m.container} {m.text}") & topic
            for x in self.store.near(m.ts, self.days, pq.asker, list({pq.asker, *pq.people()})):
                if x.source == m.source or x.msg_id in have:
                    continue
                shared_people = len(set(x.participants) & set(people)) >= min(2, len(people))
                x_terms = stems(f"{x.container} {x.text}") & seed_terms
                # a shared topic term is required; a shared value alone ("2", "12") links too much
                if shared_people and x_terms and (values(x.text) & seed_vals or len(x_terms) >= min(2, len(topic))):
                    add(x.msg_id, h.score * 0.98, "cross_app")

        for e in self.graph.expand([h.msg_id for h in hits[: self.seeds]], pq, allowed):
            base = next((h.score for h in hits if h.msg_id == e.src_msg), 0.0)
            add(e.dst_msg, base * 0.97 * e.weight, f"graph:{e.relation}")
        return added
