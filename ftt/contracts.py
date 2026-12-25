"""Shared data contracts between ingestion, the graph (Part A) and retrieval (Part B).

Changing a field here is a cross-team change: update docs/CONTRACTS.md in the same commit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Literal, Protocol

Source = Literal["slack", "gmail", "imessage"]
SOURCES: tuple[Source, ...] = ("slack", "gmail", "imessage")


@dataclass
class Identity:
    person_id: str
    display_name: str
    handles: dict[str, list[str]] = field(default_factory=dict)  # source -> handles (email, @slack, phone)
    aliases: list[str] = field(default_factory=list)  # nicknames, first names
    org: str = ""


@dataclass
class Message:
    msg_id: str
    source: Source
    thread_id: str
    author_id: str
    participants: list[str]  # person_ids who were in the conversation
    ts: datetime
    text: str
    reply_to: str | None = None
    acl: list[str] = field(default_factory=list)  # person_ids allowed to see it; empty means participants
    container: str = ""  # Slack channel, email subject, or iMessage chat name

    def allowed(self) -> list[str]:
        return self.acl or self.participants

    def to_json(self) -> dict:
        d = asdict(self)
        d["ts"] = self.ts.isoformat()
        return d

    @staticmethod
    def from_json(d: dict) -> "Message":
        d = dict(d)
        d["ts"] = datetime.fromisoformat(d["ts"])
        return Message(**d)


@dataclass
class TimeWindow:
    start: datetime | None = None
    end: datetime | None = None

    def contains(self, ts: datetime) -> bool:
        return (self.start is None or ts >= self.start) and (self.end is None or ts < self.end)


@dataclass
class PersonMention:
    surface: str  # what the user typed, e.g. "alex"
    candidates: list[str]  # person_ids it could mean
    resolved: str | None = None  # chosen person_id, if any
    how: str = ""  # "unique", "memory", "user_choice", "retrieval_margin"


@dataclass
class ParsedQuery:
    raw: str
    asker: str
    mentions: list[PersonMention] = field(default_factory=list)
    window: TimeWindow = field(default_factory=TimeWindow)
    sources: list[Source] = field(default_factory=list)
    topic_terms: list[str] = field(default_factory=list)
    intent: str = "find"  # "find", "when", "what_value", "who"

    def people(self) -> list[str]:
        return [m.resolved for m in self.mentions if m.resolved]


@dataclass
class Hit:
    msg_id: str
    score: float
    parts: dict[str, float] = field(default_factory=dict)  # per-stage scores for debugging and ablations
    via: str = "retrieval"  # "retrieval", "thread", "cross_app", "graph"


@dataclass
class Citation:
    msg_id: str
    quote: str


@dataclass
class Answer:
    status: Literal["answered", "clarify", "abstain"]
    text: str
    citations: list[Citation] = field(default_factory=list)
    evidence: list[Hit] = field(default_factory=list)  # ranked set the answer was built from
    clarify: PersonMention | None = None  # set when status == "clarify"
    notes: list[str] = field(default_factory=list)  # verifier and resolution notes


# Part A plugs in here. Retrieval treats graph output as extra evidence, never as a filter,
# so a weak graph can only add candidates, not hide messages.

@dataclass
class GraphNode:
    node_id: str
    kind: str  # "decision", "claim", "person", "topic", ...
    label: str
    msg_ids: list[str]  # provenance: messages that support this node
    valid_from: datetime | None = None
    valid_to: datetime | None = None  # set when superseded
    superseded_by: str | None = None


@dataclass
class GraphEdge:
    src_msg: str
    dst_msg: str
    relation: str  # "proposes", "confirms", "supersedes", "follows_up", ...
    weight: float = 1.0


class GraphProvider(Protocol):
    def search_nodes(self, query: ParsedQuery, allowed_msg_ids: set[str], k: int) -> list[tuple[GraphNode, float]]: ...

    def expand(self, seed_msg_ids: list[str], query: ParsedQuery, allowed_msg_ids: set[str]) -> list[GraphEdge]: ...


class NullGraph:
    """Default until Part A lands: contributes nothing."""

    def search_nodes(self, query, allowed_msg_ids, k):
        return []

    def expand(self, seed_msg_ids, query, allowed_msg_ids):
        return []
