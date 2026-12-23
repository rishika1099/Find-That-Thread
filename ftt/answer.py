"""Answer generation, abstention, and citation verification.

ExtractiveAnswerer needs no model: it quotes the message that concludes the decision and cites
the messages around it. ClaudeAnswerer writes a prose answer; whatever it says goes through the
same Verifier, so an answer that cites a message outside the evidence, or states a number no
cited message contains, is replaced by an abstention.
"""
from __future__ import annotations

import os
import re
from typing import Literal

from .contracts import Answer, Citation, Hit, ParsedQuery
from .rerank import VALUE
from .store import Store

SOURCE_NAME = {"slack": "Slack", "gmail": "Gmail", "imessage": "iMessage"}
DECIDE_Q = re.compile(r"\b(decide|decided|agree|agreed|pick|picked|choose|chose|go with|went with|settle|settled|"
                      r"lock|locked|approve|approved|sign off|signed off)\b")
SUPPORT_MIN = 0.34  # set by hand before running the eval; tune on a held-out split, not the test set
DENSE_MIN = {"minilm": 0.45, "lsa": 0.5}


def abstain_reason(pq: ParsedQuery, evidence: list[Hit], embedder: str) -> str | None:
    if not evidence:
        return "no message you can see matches the people, time and app in the question"
    top = evidence[:5]
    support = max(h.parts.get("coverage", 0.0) for h in top)
    dense = max(h.parts.get("dense", 0.0) for h in top)
    if support < SUPPORT_MIN and dense < DENSE_MIN.get(embedder, 0.5):
        return f"evidence is too weak (term coverage {support:.2f}, similarity {dense:.2f})"
    if DECIDE_Q.search(pq.raw.lower()) and not any(h.parts.get("decision") for h in evidence[:8]):
        return "the question asks about a decision, but no top message records one"
    return None


def describe(store: Store, msg_id: str) -> str:
    m = store.get(msg_id)
    where = {"slack": f" {m.container}" if m.container.startswith("#") else " DM",
             "gmail": f' ("{m.container}")', "imessage": ""}[m.source]
    return f"{store.name(m.author_id)} in {SOURCE_NAME[m.source]}{where}, {m.ts:%b %-d, %Y %-I:%M %p}"


class ExtractiveAnswerer:
    def __init__(self, store: Store):
        self.store = store

    def answer(self, pq: ParsedQuery, evidence: list[Hit]) -> Answer:
        def cov(h):
            return h.parts.get("coverage", 0.0)

        def ts(h):
            return self.store.get(h.msg_id).ts

        pool = evidence[:8]
        best = max(cov(h) for h in pool)
        # the decision cluster: strong topical matches plus their thread-mates
        msgs = {h.msg_id: self.store.get(h.msg_id) for h in pool}
        named = set(pq.people())
        # when the question names people, only their words (or the asker's) can be the conclusion
        speakers = [h for h in pool if not named or msgs[h.msg_id].author_id in named | {pq.asker}] or pool
        strong = [h for h in speakers if best and cov(h) >= 0.75 * best] or speakers[:1]
        threads = {msgs[h.msg_id].thread_id for h in strong}
        convos = {(msgs[h.msg_id].source, msgs[h.msg_id].container) for h in strong}

        def near_strong(h):  # same conversation, a few days from a strong match, still on topic
            m = msgs[h.msg_id]
            return cov(h) > 0 and (m.source, m.container) in convos and any(
                abs((m.ts - msgs[s.msg_id].ts).days) <= 7 for s in strong)

        def linked(h):  # pulled in by cross-app or graph expansion from the named people
            return h.via.startswith(("cross_app", "graph")) and h in speakers

        cluster = strong + [h for h in pool if h not in strong and (
            msgs[h.msg_id].thread_id in threads or near_strong(h) or linked(h))]
        if pq.intent == "earliest":
            valued = [h for h in strong if VALUE.search(msgs[h.msg_id].text)]
            conclusion = min(valued or strong, key=ts)
        else:
            decided = [h for h in cluster if h.parts.get("decision")]
            conclusion = max(decided, key=ts) if decided else cluster[0]
        def informative(h):  # a related line has to add something: a value, a decision, or the same thread
            m = msgs[h.msg_id]
            return bool(h.parts.get("decision") or VALUE.search(m.text) or m.thread_id == msgs[conclusion.msg_id].thread_id)

        support = sorted([h for h in cluster if h.msg_id != conclusion.msg_id and informative(h)], key=lambda h: -h.score)[:3]
        support.sort(key=ts)

        c = self.store.get(conclusion.msg_id)
        lines = [f'{describe(self.store, c.msg_id)}: "{c.text}"']
        if support:
            lines.append("Related:")
            lines += [f'  {describe(self.store, h.msg_id)}: "{self.store.get(h.msg_id).text}"' for h in support]
        cites = [Citation(h.msg_id, self.store.get(h.msg_id).text) for h in [conclusion, *support]]
        return Answer("answered", "\n".join(lines), cites, evidence)


class Verifier:
    NUM = re.compile(r"\d+(?:\.\d+)?")

    def __init__(self, store: Store):
        self.store = store

    def check(self, pq: ParsedQuery, ans: Answer, allowed: set[str]) -> Answer:
        ev = {h.msg_id for h in ans.evidence}
        kept = [c for c in ans.citations if c.msg_id in ev and c.msg_id in allowed]
        notes = [f"dropped citation {c.msg_id}: not in the evidence set" for c in ans.citations if c not in kept]
        cited_text = " ".join(self.store.get(c.msg_id).text for c in kept).replace(",", "")
        unsupported = [n for n in self.NUM.findall(ans.text.replace(",", ""))
                       if n not in cited_text and n not in pq.raw and not self._is_date_part(n, kept)]
        if not kept:
            return Answer("abstain", "I couldn't find a message that answers this.", [], ans.evidence,
                          notes=notes + ["no valid citations left"])
        if unsupported:
            return Answer("abstain", "I couldn't find a message that answers this.", [], ans.evidence,
                          notes=notes + [f"answer states {', '.join(unsupported)}, which no cited message contains"])
        ans.citations, ans.notes = kept, ans.notes + notes
        return ans

    def _is_date_part(self, n: str, cites: list[Citation]) -> bool:
        stamps = " ".join(f"{self.store.get(c.msg_id).ts:%Y %m %d %-d %-I %M}" for c in cites)
        return n in stamps.split()


class ClaudeAnswerer:
    """Optional. Uses `ant auth login` credentials or ANTHROPIC_API_KEY; set FTT_CLAUDE_MODEL to override."""

    def __init__(self, store: Store, client=None):
        import anthropic
        from pydantic import BaseModel

        class Draft(BaseModel):
            status: Literal["answered", "abstain"]
            answer: str
            citations: list[str]

        self.Draft = Draft
        self.store = store
        self.client = client or anthropic.Anthropic()
        self.model = os.environ.get("FTT_CLAUDE_MODEL", "claude-opus-5-6")

    SYSTEM = ("You answer questions about the user's own past conversations across Slack, Gmail and iMessage. "
              "Use only the messages provided. Cite the ID of every message your answer relies on. "
              "When a later message changes an earlier value, give the later value first and mention the earlier one. "
              "If the messages do not answer the question, set status to abstain and say so briefly.")

    def answer(self, pq: ParsedQuery, evidence: list[Hit]) -> Answer:
        msgs = sorted(evidence, key=lambda h: self.store.get(h.msg_id).ts)
        listing = "\n".join(f"[{h.msg_id}] {describe(self.store, h.msg_id)}: {self.store.get(h.msg_id).text}" for h in msgs)
        prompt = (f"Asked by: {self.store.name(pq.asker)}\nToday: {self.store.now:%B %-d, %Y}\n"
                  f"Question: {pq.raw}\n\nMessages:\n{listing}")
        try:
            resp = self.client.beta.messages.parse(
                model=self.model, max_tokens=16000, system=self.SYSTEM,
                messages=[{"role": "user", "content": prompt}], output_format=self.Draft,
                betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"})
        except Exception as e:  # network, auth, or a schema parse failure: fall back to abstaining
            return Answer("abstain", "The answer model was unavailable.", [], evidence, notes=[f"model error: {type(e).__name__}"])
        if resp.stop_reason != "end_turn" or resp.parsed_output is None:
            return Answer("abstain", "The answer model gave no usable answer.", [], evidence, notes=[f"stop_reason {resp.stop_reason}"])
        d = resp.parsed_output
        if d.status == "abstain":
            return Answer("abstain", d.answer, [], evidence, notes=["model abstained"])
        cites = [Citation(i, self.store.get(i).text if i in {h.msg_id for h in evidence} else "") for i in d.citations]
        return Answer("answered", d.answer, cites, evidence)
