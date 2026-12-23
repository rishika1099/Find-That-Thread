"""Slack workspace export (the zip from Settings > Import/Export, unzipped).

Layout: users.json, channels.json, groups.json (private), dms.json, mpims.json, and one folder
per conversation holding YYYY-MM-DD.json files of messages.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..contracts import Identity, Message
from . import slug


def _read(p: Path):
    return json.loads(p.read_text()) if p.exists() else []


def load(root: Path) -> tuple[list[Message], list[Identity]]:
    root = Path(root)
    users = _read(root / "users.json")
    pid = {}
    identities = []
    for u in users:
        email = (u.get("profile") or {}).get("email")
        person = slug(email) if email else slug(u["id"])
        pid[u["id"]] = person
        handles = {"slack": [u["id"], "@" + u.get("name", u["id"])]}
        if email:
            handles["gmail"] = [email]
        identities.append(Identity(person, u.get("real_name") or u.get("name") or u["id"], handles, [u.get("name", "")]))

    convos = []
    for fname, kind in (("channels.json", "public"), ("groups.json", "private"), ("dms.json", "dm"), ("mpims.json", "mpim")):
        for c in _read(root / fname):
            folder = c.get("name") or c["id"]
            members = [pid.get(m, slug(m)) for m in c.get("members", [])]
            label = f"#{c['name']}" if kind in ("public", "private") and c.get("name") else "dm:" + "+".join(members)
            convos.append((root / folder, label, members))

    messages = []
    for folder, label, members in convos:
        for day in sorted(folder.glob("*.json")):
            for raw in json.loads(day.read_text()):
                if raw.get("type") != "message" or raw.get("subtype") in ("channel_join", "channel_leave", "bot_message"):
                    continue
                if not raw.get("text") or not raw.get("user"):
                    continue
                root_ts = raw.get("thread_ts") or raw["ts"]
                messages.append(Message(
                    msg_id=f"slack:{label}:{raw['ts']}", source="slack", thread_id=f"slack:{label}:{root_ts}",
                    author_id=pid.get(raw["user"], slug(raw["user"])), participants=list(members),
                    ts=datetime.fromtimestamp(float(raw["ts"])), text=raw["text"],
                    reply_to=f"slack:{label}:{raw['thread_ts']}" if raw.get("thread_ts") and raw["thread_ts"] != raw["ts"] else None,
                    container=label))
    return messages, identities
