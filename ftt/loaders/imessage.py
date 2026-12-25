"""iMessage from a copy of macOS Messages' chat.db.

Copy ~/Library/Messages/chat.db somewhere first (reading it in place needs Full Disk Access and
races with Messages). Opened read-only. Messages whose text lives only in attributedBody (some
newer macOS versions) are skipped for now.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from ..contracts import Identity, Message
from . import slug

APPLE_EPOCH = datetime(2001, 1, 1)

SQL = """
select m.ROWID id, m.text, m.date, m.is_from_me, h.id handle, c.ROWID chat_id, c.chat_identifier, c.display_name
from message m
join chat_message_join cmj on cmj.message_id = m.ROWID
join chat c on c.ROWID = cmj.chat_id
left join handle h on h.ROWID = m.handle_id
where m.text is not null and m.text != ''
order by m.date
"""


def apple_time(v: int) -> datetime:
    secs = v / 1e9 if v > 1e11 else v  # nanoseconds since macOS 10.13, seconds before
    return APPLE_EPOCH + timedelta(seconds=secs)


def load(path: Path, me: str = "me") -> tuple[list[Message], list[Identity]]:
    db = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    members: dict[int, list[str]] = {}
    for r in db.execute("select chj.chat_id, h.id from chat_handle_join chj join handle h on h.ROWID = chj.handle_id"):
        members.setdefault(r[0], []).append(r[1])
    me_id = slug(me)
    people = {me_id: Identity(me_id, "Me", {"imessage": [me]})}
    messages = []
    for r in db.execute(SQL):
        handles = members.get(r["chat_id"], [])
        for h in handles:
            people.setdefault(slug(h), Identity(slug(h), h, {"imessage": [h]}))
        parts = sorted({me_id, *(slug(h) for h in handles)})
        author = me_id if r["is_from_me"] else slug(r["handle"] or "unknown")
        messages.append(Message(f"imessage:{r['id']}", "imessage", f"imessage:{r['chat_identifier']}", author, parts,
                                apple_time(r["date"]), r["text"], container=r["display_name"] or ", ".join(handles)))
    db.close()
    return messages, list(people.values())
