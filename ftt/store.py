"""SQLite index: messages, access lists, FTS5 keyword index, dense vectors, and memory tables.

Every read path joins on the access list first, so a message the asker cannot see is never a
candidate for any later stage.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

from . import embed
from .contracts import Identity, Message, ParsedQuery

SCHEMA = """
create table messages(msg_id text primary key, source text, thread_id text, author_id text, ts text,
                      text text, reply_to text, container text, participants text, row integer);
create table acl(msg_id text, person_id text);
create index acl_person on acl(person_id, msg_id);
create table parts(msg_id text, person_id text);
create index parts_person on parts(person_id, msg_id);
create index msg_thread on messages(thread_id, ts);
create index msg_ts on messages(ts);
create table identities(person_id text primary key, display_name text, org text, handles text, aliases text);
create virtual table fts using fts5(msg_id unindexed, body, tokenize='porter unicode61');
create table meta(k text primary key, v text);
create table alias_memory(asker text, surface text, person_id text, topic text, ts text);
create table query_log(asker text, query text, status text, msg_ids text, ts text);
"""

_TOKEN = re.compile(r"[a-z0-9]+")


def fts_query(terms: list[str]) -> str:
    toks = []
    for t in terms:
        toks += _TOKEN.findall(t.lower())
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))


class Store:
    def __init__(self, path: Path, embedder=None):
        self.path = Path(path)
        self.db = sqlite3.connect(self.path / "index.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.embedder = embedder or embed.load(self.path)
        self.vecs = np.load(self.path / "vectors.npy")
        self.ids = json.loads((self.path / "vector_ids.json").read_text())
        self.row = {m: i for i, m in enumerate(self.ids)}
        self.people = {r["person_id"]: Identity(r["person_id"], r["display_name"], json.loads(r["handles"]),
                                                json.loads(r["aliases"]), r["org"])
                       for r in self.db.execute("select * from identities")}
        self.now = datetime.fromisoformat(self.meta("now") or datetime.now().isoformat())
        self._cache: dict[str, Message] = {}

    # building

    @staticmethod
    def build(path: Path, messages: list[Message], identities: list[Identity], now: datetime | None = None,
              embedder_kind: str = "auto") -> "Store":
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        dbfile = path / "index.db"
        if dbfile.exists():
            dbfile.unlink()
        db = sqlite3.connect(dbfile)
        db.executescript(SCHEMA)
        names = {p.person_id: p.display_name for p in identities}
        db.executemany("insert into identities values (?,?,?,?,?)",
                       [(p.person_id, p.display_name, p.org, json.dumps(p.handles), json.dumps(p.aliases)) for p in identities])
        messages = sorted(messages, key=lambda m: (m.ts, m.msg_id))
        prev_in_thread: dict[str, Message] = {}
        dense_texts = []
        for i, m in enumerate(messages):
            db.execute("insert into messages values (?,?,?,?,?,?,?,?,?,?)",
                       (m.msg_id, m.source, m.thread_id, m.author_id, m.ts.isoformat(), m.text, m.reply_to,
                        m.container, json.dumps(m.participants), i))
            db.executemany("insert into acl values (?,?)", [(m.msg_id, p) for p in set(m.allowed())])
            db.executemany("insert into parts values (?,?)", [(m.msg_id, p) for p in set(m.participants)])
            body = f"{m.container} {names.get(m.author_id, m.author_id)}: {m.text}"
            db.execute("insert into fts values (?,?)", (m.msg_id, body))
            prev = prev_in_thread.get(m.thread_id)
            dense_texts.append((f"{prev.text} " if prev else "") + body)
            prev_in_thread[m.thread_id] = m
        db.execute("insert into meta values ('now', ?)", ((now or datetime.now()).isoformat(),))
        db.commit()
        db.close()
        enc = embed.make(embedder_kind).fit(dense_texts)
        np.save(path / "vectors.npy", enc.encode(dense_texts))
        (path / "vector_ids.json").write_text(json.dumps([m.msg_id for m in messages]))
        enc.save(path)
        return Store(path, enc)

    # reads

    def meta(self, k: str) -> str | None:
        r = self.db.execute("select v from meta where k=?", (k,)).fetchone()
        return r[0] if r else None

    def get(self, msg_id: str) -> Message:
        if msg_id not in self._cache:
            r = self.db.execute("select * from messages where msg_id=?", (msg_id,)).fetchone()
            acl = [a[0] for a in self.db.execute("select person_id from acl where msg_id=?", (msg_id,))]
            self._cache[msg_id] = Message(r["msg_id"], r["source"], r["thread_id"], r["author_id"],
                                          json.loads(r["participants"]), datetime.fromisoformat(r["ts"]), r["text"],
                                          r["reply_to"], acl, r["container"])
        return self._cache[msg_id]

    def name(self, person_id: str) -> str:
        p = self.people.get(person_id)
        return p.display_name if p else person_id

    def allowed(self, asker: str) -> set[str]:
        return {r[0] for r in self.db.execute("select msg_id from acl where person_id=?", (asker,))}

    def _filter_sql(self, pq: ParsedQuery, use_filters: bool) -> tuple[str, list, list[str], list]:
        joins = ["join acl a on a.msg_id = m.msg_id and a.person_id = ?"]
        jargs: list = [pq.asker]
        where, wargs = [], []
        if use_filters:
            for i, p in enumerate(pq.people()):
                joins.append(f"join parts p{i} on p{i}.msg_id = m.msg_id and p{i}.person_id = ?")
                jargs.append(p)
            if pq.window.start:
                where.append("m.ts >= ?")
                wargs.append(pq.window.start.isoformat())
            if pq.window.end:
                where.append("m.ts < ?")
                wargs.append(pq.window.end.isoformat())
            if pq.sources:
                where.append(f"m.source in ({','.join('?' * len(pq.sources))})")
                wargs += pq.sources
        return " ".join(joins), jargs, where, wargs

    def candidates(self, pq: ParsedQuery, use_filters: bool) -> list[str]:
        joins, jargs, where, wargs = self._filter_sql(pq, use_filters)
        w = (" where " + " and ".join(where)) if where else ""
        return [r[0] for r in self.db.execute(f"select m.msg_id from messages m {joins}{w}", jargs + wargs)]

    def bm25(self, pq: ParsedQuery, terms: list[str], use_filters: bool, k: int = 100) -> list[tuple[str, float]]:
        q = fts_query(terms)
        if not q:
            return []
        joins, jargs, where, wargs = self._filter_sql(pq, use_filters)
        w = " and ".join(["fts match ?"] + where)
        sql = (f"select m.msg_id, -bm25(fts) s from fts join messages m on m.msg_id = fts.msg_id {joins} "
               f"where {w} order by s desc limit ?")
        return [(r[0], r[1]) for r in self.db.execute(sql, jargs + [q] + wargs + [k])]

    def dense(self, pq: ParsedQuery, text: str, use_filters: bool, k: int = 100) -> list[tuple[str, float]]:
        cand = self.candidates(pq, use_filters)
        if not cand:
            return []
        rows = np.array([self.row[c] for c in cand])
        q = self.embedder.encode([text])[0]
        sims = self.vecs[rows] @ q
        top = np.argsort(-sims)[:k]
        return [(cand[i], float(sims[i])) for i in top]

    def thread(self, thread_id: str, asker: str) -> list[Message]:
        rows = self.db.execute("select m.msg_id from messages m join acl a on a.msg_id = m.msg_id and a.person_id = ? "
                               "where m.thread_id = ? order by m.ts", (asker, thread_id))
        return [self.get(r[0]) for r in rows]

    def context(self, msg_id: str, asker: str, before: int = 2, after: int = 0, hours: float = 24) -> list[Message]:
        """Thread neighbors within a time window. iMessage chats are one endless thread, so the
        window keeps last week's messages from counting as context for today's."""
        m = self.get(msg_id)
        thread = self.thread(m.thread_id, asker)
        idx = next((i for i, x in enumerate(thread) if x.msg_id == msg_id), 0)
        near = [x for x in thread[max(0, idx - before): idx + after + 1]
                if abs((x.ts - m.ts).total_seconds()) <= hours * 3600]
        return near

    def near(self, ts: datetime, days: float, asker: str, people: list[str]) -> list[Message]:
        lo, hi = ts.timestamp() - days * 86400, ts.timestamp() + days * 86400
        rows = self.db.execute(
            "select m.msg_id from messages m join acl a on a.msg_id = m.msg_id and a.person_id = ? where m.ts between ? and ?",
            (asker, datetime.fromtimestamp(lo).isoformat(), datetime.fromtimestamp(hi).isoformat()))
        out = []
        for r in rows:
            m = self.get(r[0])
            if all(p in m.participants for p in people):
                out.append(m)
        return out

    # memory

    def remember_alias(self, asker: str, surface: str, person_id: str, topic: list[str]):
        self.db.execute("insert into alias_memory values (?,?,?,?,?)",
                        (asker, surface.lower(), person_id, json.dumps(topic), datetime.now().isoformat()))
        self.db.commit()

    def recall_alias(self, asker: str, surface: str, topic: list[str]) -> str | None:
        best, best_overlap = None, 0
        for r in self.db.execute("select person_id, topic from alias_memory where asker=? and surface=? order by ts desc",
                                 (asker, surface.lower())):
            overlap = len(set(json.loads(r[1])) & set(topic))
            if overlap > best_overlap:
                best, best_overlap = r[0], overlap
        return best

    def clear_memory(self):
        self.db.execute("delete from alias_memory")
        self.db.execute("delete from query_log")
        self.db.commit()

    def log_query(self, asker: str, query: str, status: str, msg_ids: list[str]):
        self.db.execute("insert into query_log values (?,?,?,?,?)",
                        (asker, query, status, json.dumps(msg_ids), datetime.now().isoformat()))
        self.db.commit()
