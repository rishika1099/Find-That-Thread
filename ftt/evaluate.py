"""Evaluation harness: retrieval, answer, abstention, clarification and leakage metrics per config
and per question category."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from .pipeline import ABLATIONS, Config, Engine
from .store import Store
from .synth import Question


@dataclass
class Row:
    qid: str
    category: str
    expect: str
    status: str
    status_ok: bool
    gold: list[str]
    ranked: list[str]
    cited: list[str]
    headline: str
    facts_ok: bool | None
    leaks: int
    latency: float
    notes: list[str] = field(default_factory=list)


def recall_at(gold, ranked, k):
    return len(set(gold) & set(ranked[:k])) / len(gold) if gold else None


def mrr(gold, ranked):
    for i, m in enumerate(ranked):
        if m in gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at(gold, ranked, k):
    dcg = sum(1 / math.log2(i + 2) for i, m in enumerate(ranked[:k]) if m in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else None


def run_question(engine: Engine, q: Question) -> list[Row]:
    """One row per answerable turn: a clarify question yields the clarify turn and the follow-up."""
    allowed = engine.allowed(q.asker)
    rows = []
    ans, tr = engine.ask(q.question, q.asker)
    turns = [(ans, tr, q.expect, q.gold_msg_ids, q.key_facts, q.qid, q.category)]
    if q.expect == "clarify" and ans.status == "clarify" and q.choice:
        ans2, tr2 = engine.ask(q.question, q.asker, {ans.clarify.surface: q.choice})
        turns.append((ans2, tr2, "answered", q.followup_gold, q.followup_facts, q.qid + "b", "after_clarify"))
    for a, t, expect, gold, facts, qid, cat in turns:
        ranked = [h.msg_id for h in a.evidence]
        cited = [c.msg_id for c in a.citations]
        headline = a.text.split("\n")[0]
        # where an earlier value was superseded, only the headline counts: quoting both values is not an answer
        checked = headline if cat == "supersession" else a.text
        rows.append(Row(qid, cat, expect, a.status, a.status == expect, gold, ranked, cited, headline,
                        all(f.lower() in checked.lower() for f in facts) if expect == "answered" and facts else None,
                        sum(1 for m in set(ranked) | set(cited) if m not in allowed), t.timings.get("total", 0.0),
                        a.notes))
    return rows


def run(store: Store, questions: list[Question], config: Config, graph=None) -> list[Row]:
    rows = []
    for q in questions:
        store.clear_memory()  # each question starts with no remembered aliases
        engine = Engine(store, config, graph=graph, memory=True)
        rows += run_question(engine, q)
    store.clear_memory()
    return rows


def summarize(rows: list[Row]) -> dict[str, float]:
    ans = [r for r in rows if r.expect == "answered" and r.gold]
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else float("nan")
    cited_prec = [len(set(r.cited) & set(r.gold)) / len(r.cited) for r in ans if r.cited]
    lat = sorted(r.latency for r in rows)
    return {
        "n": len(rows),
        "status_acc": mean([r.status_ok for r in rows]),
        "recall@5": mean([recall_at(r.gold, r.ranked, 5) for r in ans]),
        "recall@10": mean([recall_at(r.gold, r.ranked, 10) for r in ans]),
        "complete@10": mean([float(set(r.gold) <= set(r.ranked[:10])) for r in ans]),
        "mrr": mean([mrr(r.gold, r.ranked) for r in ans]),
        "ndcg@10": mean([ndcg_at(r.gold, r.ranked, 10) for r in ans]),
        "answer_acc": mean([bool(r.facts_ok) and r.status == "answered" for r in rows if r.facts_ok is not None]),
        "cite_precision": mean(cited_prec),
        "abstain_acc": mean([r.status == "abstain" for r in rows if r.expect == "abstain"]),
        "false_abstain": mean([r.status == "abstain" for r in rows if r.expect == "answered"]),
        "clarify_acc": mean([r.status == "clarify" for r in rows if r.expect == "clarify"]),
        "leaks": sum(r.leaks for r in rows),
        "p50_ms": 1000 * statistics.median(lat) if lat else 0.0,
        "p95_ms": 1000 * lat[int(0.95 * (len(lat) - 1))] if lat else 0.0,
    }


def by_category(rows: list[Row]) -> dict[str, dict[str, float]]:
    groups = defaultdict(list)
    for r in rows:
        groups[r.category].append(r)
    return {c: summarize(rs) for c, rs in sorted(groups.items())}


def fmt(x: float) -> str:
    return "n/a" if x != x else f"{x:.2f}"


def ablation_table(store: Store, questions: list[Question], configs: list[Config] | None = None) -> tuple[str, dict]:
    configs = configs or ABLATIONS
    cols = ["recall@10", "complete@10", "mrr", "ndcg@10", "answer_acc", "status_acc", "abstain_acc", "clarify_acc", "leaks", "p50_ms"]
    out = ["| Configuration | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    results = {}
    for cfg in configs:
        rows = run(store, questions, cfg)
        s = summarize(rows)
        results[cfg.name] = {"summary": s, "rows": rows}
        out.append(f"| {cfg.name} | " + " | ".join(str(s[c]) if c == "leaks" else
                                                   (f"{s[c]:.0f}" if c == "p50_ms" else fmt(s[c])) for c in cols) + " |")
    return "\n".join(out), results


def category_table(rows: list[Row]) -> str:
    cols = ["n", "status_acc", "recall@10", "answer_acc"]
    out = ["| Category | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for cat, s in by_category(rows).items():
        out.append(f"| {cat} | " + " | ".join(str(s[c]) if c == "n" else fmt(s[c]) for c in cols) + " |")
    return "\n".join(out)
