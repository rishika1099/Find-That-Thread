"""FastAPI app: a JSON API over the pipeline and a single static page."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..pipeline import Engine
from ..store import Store

STATIC = Path(__file__).parent / "static"


class AskBody(BaseModel):
    question: str
    asker: str = "jordan"
    choices: dict[str, str] = {}


def create_app(index: Path) -> FastAPI:
    store = Store(index)
    engine = Engine(store)
    app = FastAPI(title="Find That Thread")

    def msg(mid: str, **extra) -> dict:
        m = store.get(mid)
        return {"id": m.msg_id, "source": m.source, "container": m.container, "ts": m.ts.isoformat(),
                "author": store.name(m.author_id), "author_id": m.author_id, "thread": m.thread_id, "text": m.text, **extra}

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/people")
    def people():
        return [{"id": p.person_id, "name": p.display_name, "org": p.org} for p in store.people.values()]

    @app.post("/api/ask")
    def ask(body: AskBody):
        if body.asker not in store.people:
            return {"status": "abstain", "text": "Unknown user.", "citations": [], "evidence": [], "notes": []}
        ans, trace = engine.ask(body.question, body.asker, body.choices)
        pq = trace.parsed
        cited = [c.msg_id for c in ans.citations]
        return {
            "status": ans.status,
            "text": ans.text,
            "clarify": None if not ans.clarify else {
                "surface": ans.clarify.surface,
                "candidates": [{"id": c, "name": store.name(c), "org": store.people[c].org} for c in ans.clarify.candidates]},
            "citations": [msg(m) for m in cited],
            "evidence": [msg(h.msg_id, score=round(h.score, 3), via=h.via, cited=h.msg_id in cited) for h in ans.evidence],
            "notes": ans.notes,
            "parsed": {"terms": pq.topic_terms, "intent": pq.intent, "sources": pq.sources,
                       "people": [store.name(p) for p in pq.people()],
                       "window": [pq.window.start.isoformat() if pq.window.start else None,
                                  pq.window.end.isoformat() if pq.window.end else None]},
            "ms": round(1000 * trace.timings.get("total", 0.0)),
        }

    return app
