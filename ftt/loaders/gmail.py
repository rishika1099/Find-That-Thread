"""Gmail via a Google Takeout mbox file."""
from __future__ import annotations

import email.utils
import mailbox
import re
from datetime import datetime
from email.header import decode_header, make_header
from pathlib import Path

from ..contracts import Identity, Message
from . import slug

QUOTE_START = re.compile(r"^On .+wrote:\s*$|^-{2,}\s*Original Message", re.M)


def _h(v) -> str:
    return str(make_header(decode_header(v))) if v else ""


def _body(msg) -> str:
    part = None
    if msg.is_multipart():
        for p in msg.walk():
            if p.get_content_type() == "text/plain" and "attachment" not in str(p.get("Content-Disposition", "")):
                part = p
                break
    else:
        part = msg
    if part is None:
        return ""
    raw = part.get_payload(decode=True) or b""
    text = raw.decode(part.get_content_charset() or "utf-8", errors="replace")
    cut = QUOTE_START.search(text)
    text = text[: cut.start()] if cut else text
    return "\n".join(l for l in text.splitlines() if not l.startswith(">")).strip()


def load(path: Path) -> tuple[list[Message], list[Identity]]:
    people: dict[str, Identity] = {}

    def person(name: str, addr: str) -> str:
        addr = addr.lower()
        pid = slug(addr)
        if pid not in people:
            people[pid] = Identity(pid, name or addr, {"gmail": [addr]}, [name] if name else [])
        return pid

    messages = []
    for msg in mailbox.mbox(str(path)):
        if not msg.get("From") or not msg.get("Date"):
            continue
        fname, faddr = email.utils.parseaddr(_h(msg["From"]))
        author = person(fname, faddr)
        rcpts = [person(n, a) for n, a in email.utils.getaddresses(
            [_h(msg.get(h, "")) for h in ("To", "Cc")]) if a]
        refs = (msg.get("References", "") + " " + msg.get("In-Reply-To", "")).split()
        mid = msg.get("Message-ID", "").strip() or f"{faddr}:{msg['Date']}"
        root = refs[0] if refs else mid
        try:
            ts = email.utils.parsedate_to_datetime(msg["Date"]).astimezone().replace(tzinfo=None)
        except (TypeError, ValueError):
            ts = datetime.now()
        m = Message(f"gmail:{mid}", "gmail", f"gmail:{root}", author, sorted({author, *rcpts}), ts, _body(msg),
                    reply_to=f"gmail:{msg['In-Reply-To'].strip()}" if msg.get("In-Reply-To") else None,
                    container=_h(msg.get("Subject", "")))
        if m.text:
            messages.append(m)
    return messages, list(people.values())
