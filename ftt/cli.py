"""Command line: synth, ingest, index, ask, eval, serve."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_DATA = Path("data/synth")
DEFAULT_INDEX = Path("data/index")


def cmd_synth(a):
    from . import synth

    b = synth.write(Path(a.out), a.noise, a.seed)
    print(f"wrote {len(b.messages)} messages and {len(b.questions)} questions to {a.out}")


def cmd_ingest(a):
    from .loaders import gmail, imessage, merge, slack, write_dataset

    loaders = {"slack": lambda: slack.load(Path(a.path)), "gmail": lambda: gmail.load(Path(a.path)),
               "imessage": lambda: imessage.load(Path(a.path), a.me or "me")}
    msgs, ids = loaders[a.source]()
    msgs, ids = merge(msgs, ids, Path(a.identities) if a.identities else None)
    write_dataset(Path(a.out), msgs, ids)
    print(f"wrote {len(msgs)} {a.source} messages, {len(ids)} people to {a.out}")


def cmd_index(a):
    from .loaders import read_dataset
    from .store import Store

    msgs, ids = [], {}
    meta_now = None
    for d in a.data:
        m, i, meta = read_dataset(Path(d))
        msgs += m
        for ident in i:
            ids.setdefault(ident.person_id, ident)
        meta_now = meta.get("now", meta_now)
    now = datetime.fromisoformat(meta_now) if meta_now else datetime.now()
    st = Store.build(Path(a.index), msgs, list(ids.values()), now, a.embedder)
    print(f"indexed {len(msgs)} messages for {len(ids)} people into {a.index} (embedder: {st.embedder.name})")


def _engine(a, **kw):
    from .pipeline import Config, Engine
    from .store import Store

    return Engine(Store(Path(a.index)), Config(rerank=a.rerank, answerer=a.answerer), **kw)


def cmd_ask(a):
    eng = _engine(a)
    choices = dict(c.split("=", 1) for c in a.choose)
    ans, trace = eng.ask(a.question, a.asker, choices)
    print(ans.text)
    if ans.status == "clarify":
        for c in ans.clarify.candidates:
            print(f"  --choose {ans.clarify.surface}={c}")
    for i, c in enumerate(ans.citations, 1):
        m = eng.store.get(c.msg_id)
        print(f"  [{i}] {m.source} {m.container} {m.ts:%Y-%m-%d %H:%M} {eng.store.name(m.author_id)}: {m.text[:90]}")
    if a.verbose:
        print("notes:", *ans.notes, sep="\n  ")
        print("parsed:", trace.parsed.topic_terms, trace.parsed.intent, trace.parsed.window, trace.parsed.sources)


def cmd_eval(a):
    from . import evaluate
    from .pipeline import ABLATIONS, Config
    from .store import Store
    from .synth import load_questions

    st = Store(Path(a.index))
    qs = load_questions(Path(a.questions))
    configs = ABLATIONS if a.ablate else [Config(rerank=a.rerank)]
    table, results = evaluate.ablation_table(st, qs, configs)
    full_rows = results[configs[-1].name]["rows"]
    print(f"Embedder: {st.embedder.name}, questions: {len(qs)}\n\n{table}\n\nBy category ({configs[-1].name}):\n")
    print(evaluate.category_table(full_rows))
    if a.failures:
        print("\nFailures:")
        for r in full_rows:
            if not r.status_ok or r.facts_ok is False:
                print(f"  {r.qid} [{r.category}] expected {r.expect}, got {r.status}: {r.headline[:100]} {r.notes[-1:] }")
    if a.out:
        Path(a.out).write_text(json.dumps({k: v["summary"] for k, v in results.items()}, indent=1))


def cmd_serve(a):
    import uvicorn

    from .web.app import create_app

    uvicorn.run(create_app(Path(a.index)), host=a.host, port=a.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ftt", description="Find That Thread")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate the synthetic workspace and test questions")
    s.add_argument("--out", default=str(DEFAULT_DATA))
    s.add_argument("--noise", type=int, default=3000)
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("ingest", help="convert an app export into a dataset folder")
    s.add_argument("source", choices=["slack", "gmail", "imessage"])
    s.add_argument("path", help="Slack export folder, Takeout .mbox file, or a copy of chat.db")
    s.add_argument("--out", required=True)
    s.add_argument("--me", help="your phone number or email, for iMessage")
    s.add_argument("--identities", help="optional JSON mapping of people to their handles across apps")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("index", help="build the search index from one or more dataset folders")
    s.add_argument("--data", nargs="+", default=[str(DEFAULT_DATA)])
    s.add_argument("--index", default=str(DEFAULT_INDEX))
    s.add_argument("--embedder", default="auto", choices=["auto", "minilm", "lsa"])
    s.set_defaults(fn=cmd_index)

    for name, fn, helptext in (("ask", cmd_ask, "ask a question"), ("eval", cmd_eval, "run the evaluation"),
                               ("serve", cmd_serve, "run the web UI")):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--index", default=str(DEFAULT_INDEX))
        s.add_argument("--rerank", default="features", choices=["none", "features", "cross"])
        s.add_argument("--answerer", default="extractive", choices=["extractive", "claude"])
        s.set_defaults(fn=fn)
        if name == "ask":
            s.add_argument("question")
            s.add_argument("--as", dest="asker", default="jordan")
            s.add_argument("--choose", action="append", default=[], help="resolve a name, e.g. alex=alex_rivera")
            s.add_argument("-v", "--verbose", action="store_true")
        if name == "eval":
            s.add_argument("--questions", default=str(DEFAULT_DATA / "questions.jsonl"))
            s.add_argument("--ablate", action="store_true", help="run every ablation configuration")
            s.add_argument("--failures", action="store_true")
            s.add_argument("--out", help="write summary JSON here")
        if name == "serve":
            s.add_argument("--host", default="127.0.0.1")
            s.add_argument("--port", type=int, default=8000)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
