import pytest

from ftt.answer import Verifier
from ftt.contracts import Answer, Citation, GraphEdge, GraphNode, Hit
from ftt.evaluate import run_question
from ftt.pipeline import ABLATIONS, Config, Engine
from ftt.retrieve import rrf


def test_rrf_rewards_agreement():
    s = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert s["a"] == s["b"] > s["c"] > 0 and s["c"] == s["d"]


def test_q4_answer_cites_slack_and_email(store):
    ans, trace = Engine(store, memory=False).ask("where did alex and i decide on the Q4 number?", "jordan")
    assert ans.status == "answered"
    assert "2.4" in ans.text.split("\n")[0]
    sources = {store.get(c.msg_id).source for c in ans.citations}
    assert {"slack", "gmail"} <= {store.get(h.msg_id).source for h in ans.evidence}
    assert sources
    assert trace.parsed.mentions[0].resolved == "alex_chen"


def test_ambiguous_alex_asks_then_answers(store):
    eng = Engine(store, memory=False)
    ans, _ = eng.ask("what deadline did alex give me?", "jordan")
    assert ans.status == "clarify" and set(ans.clarify.candidates) == {"alex_chen", "alex_rivera"}
    ans, _ = eng.ask("what deadline did alex give me?", "jordan", {"alex": "alex_rivera"})
    assert ans.status == "answered" and "Dec 1" in ans.text.split("\n")[0]


def test_memory_remembers_a_choice_for_the_same_topic(store):
    store.clear_memory()
    eng = Engine(store, memory=True)
    eng.ask("what deadline did alex give me?", "jordan", {"alex": "alex_chen"})
    ans, trace = eng.ask("what's the deadline alex mentioned?", "jordan")
    assert ans.status == "answered" and trace.parsed.mentions[0].how == "memory"
    store.clear_memory()


def test_private_dm_never_reaches_a_non_member(store, questions):
    for cfg in ABLATIONS:
        eng = Engine(store, cfg, memory=False)
        for q in questions:
            for row in run_question(eng, q):
                assert row.leaks == 0, (cfg.name, q.qid)
    ans, _ = Engine(store, memory=False).ask("did priya and marcus talk about the reorg?", "jordan")
    assert ans.status == "abstain"
    ans, _ = Engine(store, memory=False).ask("what did marcus and i say about the reorg?", "priya")
    assert ans.status == "answered" and "January" in ans.text


def test_unanswerable_abstains(store):
    ans, _ = Engine(store, memory=False).ask("what did sam and i decide about the conference booth?", "jordan")
    assert ans.status == "abstain" and ans.notes


def test_supersession_latest_and_earliest(store):
    eng = Engine(store, memory=False)
    final, _ = eng.ask("what's the final launch date?", "jordan")
    assert "Nov 10" in final.text.split("\n")[0]
    first, _ = eng.ask("what was the first Q4 number alex chen floated?", "jordan")
    assert "2.1" in first.text.split("\n")[0]


def test_verifier_rejects_bad_citations_and_unsupported_numbers(store):
    eng = Engine(store, memory=False)
    pq = eng.parser.parse("how many contractors did dana approve?", "jordan")
    pq.mentions[0].resolved = "dana"
    evidence = eng.rank(pq)
    allowed = eng.allowed("jordan")
    good = next(h for h in evidence if "approved 2" in store.get(h.msg_id).text)
    outside = Answer("answered", "Dana approved 2.", [Citation("slack-reorg-001", "")], evidence)
    assert Verifier(store).check(pq, outside, allowed).status == "abstain"
    invented = Answer("answered", "Dana approved 7 contractors.", [Citation(good.msg_id, "")], evidence)
    assert Verifier(store).check(pq, invented, allowed).status == "abstain"
    fine = Answer("answered", "Dana approved 2 contractors.", [Citation(good.msg_id, "")], evidence)
    assert Verifier(store).check(pq, fine, allowed).status == "answered"


class FakeGraph:
    def __init__(self, src, dst, nodes=()):
        self.src, self.dst, self.nodes = src, dst, list(nodes)

    def search_nodes(self, query, allowed_msg_ids, k):
        return [(n, 1.0) for n in self.nodes]

    def expand(self, seed_msg_ids, query, allowed_msg_ids):
        return [GraphEdge(s, self.dst, "confirms") for s in seed_msg_ids]


def test_graph_edges_add_evidence_but_respect_access(store):
    eng = Engine(store, Config(), graph=FakeGraph(None, "slack-reorg-001"), memory=False)
    ans, _ = eng.ask("when did marcus and i move the offsite to?", "jordan")
    assert "slack-reorg-001" not in {h.msg_id for h in ans.evidence}  # jordan cannot see it
    eng = Engine(store, Config(), graph=FakeGraph(None, "gmail-launch-002"), memory=False)
    ans, _ = eng.ask("when did marcus and i move the offsite to?", "jordan")
    assert any(h.msg_id == "gmail-launch-002" and h.via == "graph:confirms" for h in ans.evidence)


@pytest.mark.parametrize("cfg", ABLATIONS, ids=[c.name for c in ABLATIONS])
def test_every_ablation_runs(store, questions, cfg):
    eng = Engine(store, cfg, memory=False)
    rows = [r for q in questions for r in run_question(eng, q)]
    assert len(rows) >= len(questions)
    assert all(isinstance(h, Hit) for h in eng.rank(eng.parser.parse("launch date", "jordan")))


def test_graph_nodes_feed_fusion_but_never_leak(store):
    node = GraphNode("d1", "decision", "reorg in January", ["slack-reorg-001", "gmail-launch-002"])
    eng = Engine(store, Config(), graph=FakeGraph(None, "gmail-launch-002", [node]), memory=False)
    pq = eng.parser.parse("what did the team decide?", "jordan")
    (ids,) = eng.graph_lists(pq)
    assert ids == ["gmail-launch-002"]  # the private reorg DM is dropped for jordan
    assert "gmail-launch-002" in {h.msg_id for h in eng.retriever.search(pq, [ids])}


class _Resp:
    def __init__(self, stop_reason, parsed):
        self.stop_reason, self.parsed_output = stop_reason, parsed


class FakeClaude:
    """Stands in for anthropic.Anthropic(): records the request, returns a canned parse result."""

    def __init__(self, make):
        self.make, self.calls = make, []
        self.beta = self
        self.messages = self

    def parse(self, **kw):
        self.calls.append(kw)
        return self.make(kw["output_format"])


def test_claude_answerer_is_verified_like_any_other(store):
    from ftt.answer import ClaudeAnswerer

    eng = Engine(store, memory=False)
    pq = eng.parser.parse("how many contractors did dana approve?", "jordan")
    evidence = eng.rank(pq)
    good = next(h.msg_id for h in evidence if "approved 2" in store.get(h.msg_id).text)

    client = FakeClaude(lambda D: _Resp("end_turn", D(status="answered", answer="Dana approved 2 contractors.", citations=[good])))
    ans = ClaudeAnswerer(store, client).answer(pq, evidence)
    assert ans.status == "answered" and [c.msg_id for c in ans.citations] == [good]
    assert client.calls[0]["model"] == "claude-opus-5-6" and good in client.calls[0]["messages"][0]["content"]
    assert Verifier(store).check(pq, ans, eng.allowed("jordan")).status == "answered"

    liar = FakeClaude(lambda D: _Resp("end_turn", D(status="answered", answer="Dana approved 9.", citations=[good])))
    assert Verifier(store).check(pq, ClaudeAnswerer(store, liar).answer(pq, evidence), eng.allowed("jordan")).status == "abstain"

    refused = FakeClaude(lambda D: _Resp("refusal", None))
    assert ClaudeAnswerer(store, refused).answer(pq, evidence).status == "abstain"
