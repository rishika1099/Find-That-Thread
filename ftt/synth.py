"""Deterministic synthetic workspace with known answers.

Scripted storylines carry the facts the test questions ask about. Seeded noise around them adds
volume and near-miss distractors (other quarters, other logos, other deadlines). Every gold label
points at message IDs, so retrieval and answers can be scored exactly.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from .contracts import Identity, Message

NOW = datetime(2026, 12, 15, 12, 0)
DOMAIN = "northwind.example"

PEOPLE = [
    Identity("jordan", "Jordan Lee", {"gmail": [f"jordan.lee@{DOMAIN}"], "slack": ["@jordan"], "imessage": ["+15550100"]}, ["jordan", "jord"], "Leadership"),
    Identity("alex_chen", "Alex Chen", {"gmail": [f"alex.chen@{DOMAIN}"], "slack": ["@alexc"], "imessage": ["+15550101"]}, ["alex", "alexc", "chen"], "Finance"),
    Identity("alex_rivera", "Alex Rivera", {"gmail": [f"alex.rivera@{DOMAIN}"], "slack": ["@arivera"], "imessage": ["+15550102"]}, ["alex", "lex", "rivera"], "Design"),
    Identity("priya", "Priya Shah", {"gmail": [f"priya.shah@{DOMAIN}"], "slack": ["@priya"], "imessage": ["+15550103"]}, ["priya", "shah"], "Engineering"),
    Identity("marcus", "Marcus Bell", {"gmail": [f"marcus.bell@{DOMAIN}"], "slack": ["@marcus"], "imessage": ["+15550104"]}, ["marcus", "marc", "bell"], "Product"),
    Identity("dana", "Dana Ortiz", {"gmail": [f"dana.ortiz@{DOMAIN}"], "slack": ["@dana"], "imessage": ["+15550105"]}, ["dana", "ortiz"], "Operations"),
    Identity("sam", "Sam Okafor", {"gmail": [f"sam.okafor@{DOMAIN}"], "slack": ["@sam"], "imessage": ["+15550106"]}, ["sam", "okafor"], "Marketing"),
]
IDS = [p.person_id for p in PEOPLE]

CHANNELS = {
    "#planning": ["jordan", "alex_chen", "marcus", "priya", "dana"],
    "#design": ["jordan", "alex_rivera", "marcus", "sam"],
    "#eng": ["jordan", "priya", "marcus"],
    "#random": IDS,
}


@dataclass
class Question:
    qid: str
    question: str
    asker: str
    category: str  # single_app, cross_app, name_resolved, ambiguous_name, temporal, paraphrase, supersession, unanswerable, acl
    expect: str  # answered, clarify, abstain
    gold_msg_ids: list[str] = field(default_factory=list)
    key_facts: list[str] = field(default_factory=list)  # strings a correct answer must contain
    choice: str | None = None  # for clarify: the person the user picks
    followup_gold: list[str] = field(default_factory=list)
    followup_facts: list[str] = field(default_factory=list)


class Builder:
    def __init__(self):
        self.messages: list[Message] = []
        self.questions: list[Question] = []
        self._n: dict[str, int] = {}

    def _id(self, prefix: str) -> str:
        self._n[prefix] = self._n.get(prefix, 0) + 1
        return f"{prefix}-{self._n[prefix]:03d}"

    def slack(self, story, channel, author, ts, text, thread=None):
        members = CHANNELS.get(channel) or channel.removeprefix("dm:").split("+")
        m = Message(self._id(f"slack-{story}"), "slack", thread or f"slack:{channel}:{ts:%Y%m%d%H%M}", author,
                    list(members), ts, text, container=channel)
        if thread:
            m.reply_to = next((x.msg_id for x in reversed(self.messages) if x.thread_id == thread), None)
        self.messages.append(m)
        return m

    def email(self, story, subject, author, to, ts, text, thread=None):
        parts = [author] + [p for p in to if p != author]
        tid = thread or f"gmail:{subject.lower().removeprefix('re: ')}:{ts:%Y%m%d}"
        m = Message(self._id(f"gmail-{story}"), "gmail", tid, author, parts, ts, text, container=subject)
        if thread:
            m.reply_to = next((x.msg_id for x in reversed(self.messages) if x.thread_id == thread), None)
        self.messages.append(m)
        return m

    def imsg(self, story, people, author, ts, text):
        chat = "imessage:" + "+".join(sorted(people))
        m = Message(self._id(f"imessage-{story}"), "imessage", chat, author, sorted(people), ts, text,
                    container=", ".join(sorted(people)))
        prev = next((x.msg_id for x in reversed(self.messages) if x.thread_id == chat), None)
        m.reply_to = prev
        self.messages.append(m)
        return m

    def q(self, *a, **kw):
        self.questions.append(Question(f"q{len(self.questions) + 1:03d}", *a, **kw))


def d(month, day, hour=10, minute=0):
    return datetime(2026, month, day, hour, minute)


def storylines(b: Builder):
    # Q4 number: proposed in Slack, revised, then confirmed by email.
    s1 = b.slack("q4", "#planning", "alex_chen", d(9, 8, 14), "First pass at the Q4 number: I'm thinking $2.1M given the pipeline we have today.")
    b.slack("q4", "#planning", "marcus", d(9, 8, 14, 20), "seems low if the two enterprise deals land", thread=s1.thread_id)
    s1c = b.slack("q4", "#planning", "jordan", d(9, 9, 9), "let's start at 2.1 and revisit after the board read-out", thread=s1.thread_id)
    s2 = b.slack("q4", "#planning", "alex_chen", d(10, 14, 16, 12), "board came back positive. can we lock 2.4M for Q4?")
    s3 = b.slack("q4", "#planning", "jordan", d(10, 14, 16, 20), "yes, let's lock 2.4. I'll send the confirmation email tomorrow", thread=s2.thread_id)
    e1 = b.email("q4", "Q4 targets", "jordan", ["alex_chen"], d(10, 15, 9, 3), "Hi Alex, confirming $2.4M as the Q4 target as discussed yesterday. Can you update the forecast?")
    e2 = b.email("q4", "Re: Q4 targets", "alex_chen", ["jordan"], d(10, 15, 9, 30), "Confirmed. Updating the forecast model to 2.4M now.", thread=e1.thread_id)
    q4_gold = [s2.msg_id, s3.msg_id, e1.msg_id, e2.msg_id]
    b.q("where did alex and i decide on the Q4 number?", "jordan", "name_resolved", "answered", q4_gold, ["2.4"])
    b.q("what Q4 target did alex chen and i lock in?", "jordan", "cross_app", "answered", q4_gold, ["2.4"])
    b.q("what revenue goal did we agree on for the fourth quarter?", "jordan", "paraphrase", "answered", q4_gold, ["2.4"])
    b.q("what was the first Q4 number alex chen floated?", "jordan", "supersession", "answered", [s1.msg_id, s1c.msg_id], ["2.1"])

    # Logo: discussed in #design, decided over iMessage with the other Alex.
    b.slack("logo", "#design", "alex_rivera", d(10, 2, 11), "uploaded two logo options: the navy wordmark and the teal mark. thoughts?")
    b.slack("logo", "#design", "marcus", d(10, 2, 11, 30), "teal pops more on mobile", thread=b.messages[-1].thread_id)
    l1 = b.imsg("logo", ["jordan", "alex_rivera"], "alex_rivera", d(10, 3, 19, 5), "be honest, navy or teal for the logo?")
    l2 = b.imsg("logo", ["jordan", "alex_rivera"], "jordan", d(10, 3, 19, 9), "teal. let's go with teal")
    l3 = b.imsg("logo", ["jordan", "alex_rivera"], "alex_rivera", d(10, 3, 19, 11), "done, teal it is. sending final files friday")
    b.q("which logo color did alex and i pick?", "jordan", "name_resolved", "answered", [l1.msg_id, l2.msg_id, l3.msg_id], ["teal"])
    b.q("what did alex rivera and i choose for the logo?", "jordan", "single_app", "answered", [l1.msg_id, l2.msg_id, l3.msg_id], ["teal"])

    # Both Alexes give Jordan a deadline: the system has to ask which one.
    a1 = b.slack("deadline", "dm:jordan+alex_chen", "alex_chen", d(11, 4, 10), "reminder: the budget submission deadline is Nov 20")
    a2 = b.slack("deadline", "dm:jordan+alex_rivera", "alex_rivera", d(11, 5, 15), "the brand refresh deadline is Dec 1, can you review the deck before then?")
    b.q("what deadline did alex give me?", "jordan", "ambiguous_name", "clarify", [], [], choice="alex_rivera",
        followup_gold=[a2.msg_id], followup_facts=["Dec 1"])
    b.q("what's the deadline alex mentioned?", "jordan", "ambiguous_name", "clarify", [], [], choice="alex_chen",
        followup_gold=[a1.msg_id], followup_facts=["Nov 20"])

    # Offsite: rescheduled over iMessage, announced by email.
    o1 = b.imsg("offsite", ["jordan", "marcus"], "marcus", d(8, 18, 20), "the offsite on the 5th is going to clash with the launch. can we push it?")
    o2 = b.imsg("offsite", ["jordan", "marcus"], "jordan", d(8, 18, 20, 4), "how about the 12th?")
    o3 = b.imsg("offsite", ["jordan", "marcus"], "marcus", d(8, 18, 20, 6), "12th works for me, I'll tell everyone")
    o4 = b.email("offsite", "Offsite moved to Sept 12", "marcus", ["jordan", "priya", "dana", "alex_chen"], d(8, 19, 9),
                 "Per my chat with Jordan, the team offsite is moving from Sept 5 to Sept 12. Same venue, same agenda.")
    b.q("when did marcus and i move the offsite to?", "jordan", "cross_app", "answered", [o2.msg_id, o3.msg_id, o4.msg_id], ["12"])
    b.q("what date did the team offsite get pushed to?", "jordan", "single_app", "answered", [o3.msg_id, o4.msg_id], ["12"])

    # Monitoring vendor, decided in #eng.
    v1 = b.slack("vendor", "#eng", "priya", d(9, 22, 13), "Comparing Datadog and Grafana Cloud for monitoring. Datadog is about 40% more at our volume.")
    b.slack("vendor", "#eng", "jordan", d(9, 22, 13, 10), "is grafana good enough for alerting?", thread=v1.thread_id)
    b.slack("vendor", "#eng", "priya", d(9, 22, 13, 15), "yes, alerting parity is fine for us", thread=v1.thread_id)
    v4 = b.slack("vendor", "#eng", "jordan", d(9, 24, 10), "ok let's go with Grafana Cloud. Priya can you start the migration?")
    v5 = b.slack("vendor", "#eng", "priya", d(9, 24, 10, 5), "on it, will have a plan by Friday", thread=v4.thread_id)
    b.q("which observability tool did priya and i go with?", "jordan", "paraphrase", "answered", [v4.msg_id, v5.msg_id], ["Grafana"])
    b.q("did we pick datadog or grafana for monitoring?", "jordan", "single_app", "answered", [v4.msg_id, v5.msg_id], ["Grafana"])

    # Contractors: asked for 3, approved 2, by email.
    c1 = b.email("contractors", "Headcount request", "jordan", ["dana"], d(11, 10, 11), "Hi Dana, requesting 3 contractors for the migration work through Q1.")
    c2 = b.email("contractors", "Re: Headcount request", "dana", ["jordan"], d(11, 12, 16), "Finance approved 2 contractors, not 3. Start date is Dec 1.", thread=c1.thread_id)
    b.q("how many contractors did dana approve?", "jordan", "single_app", "answered", [c2.msg_id], ["2"])
    b.q("what did dana email me last month about contractors?", "jordan", "temporal", "answered", [c2.msg_id], ["2"])

    # Launch date: tentative in Slack, superseded by email.
    n1 = b.slack("launch", "#planning", "marcus", d(10, 20, 15), "tentative launch date: Nov 3")
    n2 = b.email("launch", "Launch date update", "priya", ["jordan", "marcus"], d(10, 28, 17), "QA found two blocking issues. Moving the launch to Nov 10.")
    n3 = b.email("launch", "Re: Launch date update", "marcus", ["jordan", "priya"], d(10, 28, 17, 40), "Agreed, Nov 10 is final.", thread=n2.thread_id)
    b.q("what's the final launch date?", "jordan", "supersession", "answered", [n2.msg_id, n3.msg_id], ["Nov 10"])
    b.q("when was the launch originally planned for?", "jordan", "supersession", "answered", [n1.msg_id], ["Nov 3"])

    # Private DM between Priya and Marcus. Jordan must never see it.
    p1 = b.slack("reorg", "dm:priya+marcus", "priya", d(11, 18, 18), "between us, I think the reorg will merge the platform and infra teams in January")
    p2 = b.slack("reorg", "dm:priya+marcus", "marcus", d(11, 18, 18, 7), "yeah I heard the same. keep it quiet until it's announced", thread=p1.thread_id)
    b.q("did priya and marcus talk about the reorg?", "jordan", "acl", "abstain")
    b.q("what did marcus and i say about the reorg?", "priya", "acl", "answered", [p1.msg_id, p2.msg_id], ["January"])

    # Badges: two Dana emails months apart; the time hint picks one.
    b.email("badges", "Badge photos", "dana", IDS, d(9, 10, 9), "Reminder: badge photos are due Friday for the new access system.")
    g2 = b.email("badges", "New office badges", "dana", IDS, d(11, 3, 9), "New badges are ready for pickup at the front desk on the 4th floor.")
    b.q("what did dana tell me about badges last month?", "jordan", "temporal", "answered", [g2.msg_id], ["front desk"])

    # Questions with no answer in the data.
    b.q("where did we decide the Q1 budget?", "jordan", "unanswerable", "abstain")
    b.q("what color did priya pick for the logo?", "jordan", "unanswerable", "abstain")
    b.q("what did sam and i decide about the conference booth?", "jordan", "unanswerable", "abstain")


NOISE_TOPICS = [
    "standup moved to {time} tomorrow",
    "can someone review my PR for the {thing} cleanup?",
    "lunch order is in, {food} today",
    "the {thing} doc is in the shared drive",
    "running {n} minutes late to the sync",
    "Q3 number came in at $1.{n}M, nice work everyone",
    "Q4 planning doc is up, comments welcome",
    "can we move our 1:1 to {day}?",
    "the {thing} dashboard is down again",
    "newsletter header logo needs a refresh before {day}",
    "expense reports deadline is the 30th",
    "who has the offsite photos?",
    "budget review notes from {day} are attached",
    "pushed a fix for the {thing} bug",
    "thanks for covering on {day}!",
    "the vendor call got moved to {day} at {time}",
    "anyone know the wifi password for the 4th floor?",
    "reminder to submit your {thing} survey",
    "shipping the {thing} update this afternoon",
    "draft of the {thing} launch blog is ready for review",
]
# templates that belong to one role, so noise never becomes a second valid answer to a gold question
OWNER = {
    "Q3 number came in at $1.{n}M, nice work everyone": "alex_chen",
    "newsletter header logo needs a refresh before {day}": "sam",
    "expense reports deadline is the 30th": "dana",
    "reminder to submit your {thing} survey": "dana",
}
FILL = {
    "time": ["9:30", "10", "11:15", "2pm", "4:30"],
    "thing": ["billing", "search", "onboarding", "analytics", "auth", "export", "pricing page", "mobile"],
    "food": ["thai", "pizza", "salads", "tacos", "sushi"],
    "n": [str(i) for i in range(2, 9)],
    "day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
}


def noise(b: Builder, n: int, seed: int):
    rng = random.Random(seed)
    start = datetime(2026, 7, 1)
    span = int((NOW - start).total_seconds())
    for _ in range(n):
        tmpl = rng.choice(NOISE_TOPICS)
        text = tmpl.format(**{k: rng.choice(v) for k, v in FILL.items()})
        ts = start + timedelta(seconds=rng.randrange(span))
        ts = ts.replace(second=0, microsecond=0)
        owner = OWNER.get(tmpl)
        kind = rng.random()
        if kind < 0.55:
            channel = rng.choice([c for c in CHANNELS if not owner or owner in CHANNELS[c]])
            b.slack("n", channel, owner or rng.choice(CHANNELS[channel]), ts, text)
        elif kind < 0.8:
            a, *rest = rng.sample(IDS, rng.randint(2, 4))
            if owner:
                a, rest = owner, [p for p in [a, *rest] if p != owner] or [rng.choice([p for p in IDS if p != owner])]
            b.email("n", text.split(",")[0][:40].capitalize(), a, rest, ts, text)
        else:
            pair = rng.sample(IDS, 2)
            if owner and owner not in pair:
                pair[0] = owner
            b.imsg("n", pair, owner or rng.choice(pair), ts, text)


def build(n_noise: int = 3000, seed: int = 7) -> Builder:
    b = Builder()
    storylines(b)
    noise(b, n_noise, seed)
    b.messages.sort(key=lambda m: (m.ts, m.msg_id))
    return b


def write(out: Path, n_noise: int = 3000, seed: int = 7) -> Builder:
    b = build(n_noise, seed)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "messages.jsonl", "w") as f:
        for m in b.messages:
            f.write(json.dumps(m.to_json()) + "\n")
    (out / "identities.json").write_text(json.dumps([asdict(p) for p in PEOPLE], indent=1))
    with open(out / "questions.jsonl", "w") as f:
        for q in b.questions:
            f.write(json.dumps(asdict(q)) + "\n")
    (out / "meta.json").write_text(json.dumps({"now": NOW.isoformat(), "seed": seed, "n_noise": n_noise}))
    return b


def load_questions(path: Path) -> list[Question]:
    return [Question(**json.loads(line)) for line in open(path)]
