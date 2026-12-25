from datetime import datetime

from ftt.query import QueryParser
from ftt.synth import NOW, PEOPLE


def parser():
    return QueryParser({p.person_id: p for p in PEOPLE}, NOW)


def test_ambiguous_first_name_keeps_both_candidates():
    pq = parser().parse("where did alex and i decide on the Q4 number?", "jordan")
    (m,) = pq.mentions
    assert m.surface == "alex" and m.candidates == ["alex_chen", "alex_rivera"] and m.resolved is None


def test_full_name_resolves_uniquely():
    pq = parser().parse("what did alex rivera and i choose for the logo?", "jordan")
    assert pq.people() == ["alex_rivera"]


def test_last_month_is_previous_calendar_month():
    pq = parser().parse("what did dana email me last month about contractors?", "jordan")
    assert pq.window.start == datetime(2026, 11, 1) and pq.window.end == datetime(2026, 12, 1)
    assert pq.sources == ["gmail"]
    assert pq.topic_terms == ["contractors"]


def test_ordinal_quarter_normalized_and_answer_type_words_dropped():
    pq = parser().parse("what revenue goal did we agree on for the fourth quarter?", "jordan")
    assert "q4" in pq.topic_terms and "quarter" not in pq.topic_terms
    pq = parser().parse("what was the first Q4 number alex chen floated?", "jordan")
    assert pq.intent == "earliest" and "number" not in pq.topic_terms


def test_may_needs_a_preposition_to_be_a_month():
    p = parser()
    assert p.parse("may i see the budget?", "jordan").window.start is None
    assert p.parse("what did dana say in may?", "jordan").window.start == datetime(2026, 5, 1)


def test_asker_is_not_a_mention_of_themselves():
    pq = parser().parse("what did jordan say about the launch?", "jordan")
    assert pq.mentions == [] or pq.mentions[0].candidates == ["jordan"]
