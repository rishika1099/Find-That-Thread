"""Loaders turn one app's export into Messages plus per-handle Identities.

Each loader keys people by the handle it sees (email address, Slack user id, phone number). Linking
one person's handles across apps is entity resolution (Part A); until then `merge` applies an
optional hand-written mapping file.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..contracts import Identity, Message


def slug(handle: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", handle.lower()).strip("_")


def merge(messages: list[Message], identities: list[Identity], mapping_file: Path | None = None
          ) -> tuple[list[Message], list[Identity]]:
    """mapping_file: {"person_id": {"display_name": ..., "handles": ["a@x.com", "+1555...", "U123"]}}"""
    if not mapping_file:
        return messages, identities
    mapping = json.loads(Path(mapping_file).read_text())
    to_person = {}
    for pid, spec in mapping.items():
        for h in spec.get("handles", []):
            to_person[slug(h)] = pid
    merged: dict[str, Identity] = {}
    for ident in identities:
        pid = to_person.get(ident.person_id, ident.person_id)
        spec = mapping.get(pid, {})
        target = merged.setdefault(pid, Identity(pid, spec.get("display_name", ident.display_name), {},
                                                 list(spec.get("aliases", [])), spec.get("org", "")))
        for src, hs in ident.handles.items():
            target.handles.setdefault(src, []).extend(h for h in hs if h not in target.handles.get(src, []))
        if ident.display_name and ident.display_name not in target.aliases:
            target.aliases.append(ident.display_name)

    def remap(p):
        return to_person.get(p, p)

    for m in messages:
        m.author_id = remap(m.author_id)
        m.participants = sorted({remap(p) for p in m.participants})
        m.acl = sorted({remap(p) for p in m.acl})
    return messages, list(merged.values())


def write_dataset(out: Path, messages: list[Message], identities: list[Identity], now=None):
    from dataclasses import asdict
    from datetime import datetime

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "messages.jsonl", "w") as f:
        for m in sorted(messages, key=lambda m: m.ts):
            f.write(json.dumps(m.to_json()) + "\n")
    (out / "identities.json").write_text(json.dumps([asdict(i) for i in identities], indent=1))
    (out / "meta.json").write_text(json.dumps({"now": (now or datetime.now()).isoformat()}))


def read_dataset(path: Path) -> tuple[list[Message], list[Identity], dict]:
    msgs = [Message.from_json(json.loads(line)) for line in open(path / "messages.jsonl")]
    ids = [Identity(**d) for d in json.loads((path / "identities.json").read_text())]
    meta = json.loads((path / "meta.json").read_text()) if (path / "meta.json").exists() else {}
    return msgs, ids, meta
