# Find That Thread

**Ask where a conversation happened. Get the answer, with citations, across Slack, Gmail and iMessage.**

```
$ ftt ask "where did alex and i decide on the Q4 number?"

Alex Chen in Gmail ("Re: Q4 targets"), Oct 15, 2026 9:30 AM: "Confirmed. Updating the forecast model to 2.4M now."
Related:
  Alex Chen in Slack #planning, Oct 14, 2026 4:12 PM: "board came back positive. can we lock 2.4M for Q4?"
  Jordan Lee in Slack #planning, Oct 14, 2026 4:20 PM: "yes, let's lock 2.4. I'll send the confirmation email tomorrow"
  Jordan Lee in Gmail ("Q4 targets"), Oct 15, 2026 9:03 AM: "Hi Alex, confirming $2.4M as the Q4 target as discussed yesterday. ..."
```

There are two Alexes in this workspace. Only Alex Chen has a strong Q4 thread with you, so the system picks Alex Chen without asking. For "what deadline did alex give me?", both Alexes gave you one, so it asks:

```
$ ftt ask "what deadline did alex give me?"
Which Alex do you mean: Alex Chen (Finance) or Alex Rivera (Design)?
  --choose alex=alex_chen
  --choose alex=alex_rivera
```

Decisions get made in whatever app happens to be open. A week later nobody remembers if it was a Slack thread, an email or a text. Every app has its own search, and none of them understands "alex and i" or "the Q4 number". Find That Thread indexes all three into one place and answers questions about past conversations in plain language. It cites the exact messages it used, or says it could not find them.

> **Status:** a personal project, built in two halves. **Part B (retrieval and product)** is the code in this repo: loaders, hybrid search, name resolution, permissions, evidence expansion, cited answers, an eval harness and a web UI. **Part A (the knowledge graph)** will plug in through the [`GraphProvider` contract](docs/CONTRACTS.md). The research question is whether a graph of decisions and claims beats plain retrieval, measured per question type. The numbers below are the plain-retrieval baseline it has to beat.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ".[embed]" for MiniLM embeddings, ".[llm]" for Claude answers
ftt synth                          # synthetic workspace: 3,032 messages, 22 questions with gold answers
ftt index                          # SQLite FTS5 + vectors (MiniLM if installed, else LSA)
ftt ask "what's the final launch date?"
ftt eval --ablate --failures       # the tables below
ftt serve                          # web UI at http://127.0.0.1:8000
pytest
```

Ask as someone else with `--as priya`. Their private messages are searchable only for them.

## How it works

```mermaid
flowchart LR
    A[Slack export] --> N[Loaders<br/>one Message schema]
    B[Gmail mbox] --> N
    C[iMessage chat.db] --> N
    N --> I[(SQLite FTS5<br/>+ vectors + ACL)]
    Q[Question] --> P[Query parser<br/>people, time, app, intent]
    P --> NR[Name resolution<br/>or clarify]
    NR --> R[Hybrid retrieval<br/>BM25 + dense, RRF<br/>ACL joined first]
    I --> R
    R --> RR[Feature reranker]
    RR --> X[Evidence expansion<br/>thread, cross-app, graph]
    G[(Part A graph)] -.-> R
    G -.-> X
    X --> AN[Answer + citations]
    AN --> V[Verifier]
    V --> OUT[Answer, clarify<br/>or abstain]
    M[(Memory<br/>past name choices)] <--> NR
```

1. **Loaders** map every app into one schema (`msg_id, source, thread_id, author_id, participants, ts, text, reply_to, acl, container`). Slack threads by `thread_ts`, email by `References`, iMessage by chat. See [docs/CONTRACTS.md](docs/CONTRACTS.md).
2. **Query parsing** pulls out people ("alex and i"), time ("last month", "in November"), app ("in slack", "email"), the kind of answer wanted ("which color", "what date", "the first number") and topic terms. "Fourth quarter" becomes `q4`.
3. **Name resolution.** An ambiguous first name is tried once per candidate. If one candidate's best evidence beats the other's by a clear margin, the system picks that person. Otherwise it asks. Your choice is remembered for that topic.
4. **Hybrid retrieval.** BM25 catches exact terms like "Q4" and "2.4M". Embeddings catch paraphrases. The two lists are fused with reciprocal rank fusion. Repeated boilerplate (the same reminder posted 50 times) is collapsed so it cannot crowd out a one-off message.
5. **Permissions come first.** The ACL is a SQL join inside every retrieval path, so a message the asker cannot see is never a candidate, never reranked and never shown to an answer model.
6. **Reranking** scores each candidate with its thread neighbors as context: IDF-weighted topic coverage, decision language ("let's lock", "final", "confirmed"), values, whether a named person wrote it, and dense similarity. The score is absolute, so it can also compare two name candidates.
7. **Evidence expansion** completes the story: the rest of the thread, plus follow-ups in another app among the same people a few days later (the Slack decision, then the confirming email). Part A's graph edges plug in here.
8. **Answer and verify.** The default answerer is extractive: it quotes the latest decided message as the headline and lists related ones. An optional Claude answerer (`--answerer claude`) writes prose with citations. Either way a verifier drops citations outside the evidence or the asker's access, and rejects any number that does not appear in a cited message. With weak evidence the system abstains.

## Data

Real inboxes cannot be shared or used as a benchmark, so the main dataset is **synthetic with known answers** ([`ftt/synth.py`](ftt/synth.py)): 7 people at a fictional company, and 32 scripted storyline messages hidden among 3,000 seeded noise messages over six months. Hard cases are built in on purpose:

- two people named Alex (Finance and Design), both talking to you about logos and deadlines
- values that change: a Q4 number floated at 2.1M, then locked at 2.4M; a launch moved from Nov 3 to Nov 10
- decisions that start in one app and are confirmed in another
- a private DM between two other people, which must never show up for you
- near-miss noise: other quarters, other logos, other deadlines, old badge emails
- paraphrases with no shared keywords, and questions with no answer at all

Loaders for real exports map into the same schema, so the system runs on your own data locally:

```bash
ftt ingest slack ~/Downloads/slack-export --out data/slack
ftt ingest gmail ~/Downloads/Takeout/Mail/All\ mail.mbox --out data/gmail
cp ~/Library/Messages/chat.db /tmp/chat.db && ftt ingest imessage /tmp/chat.db --me "+15550100" --out data/imessage
ftt index --data data/slack data/gmail data/imessage --index data/mine
```

Each app knows people by a different handle. Until Part A's entity resolution lands, pass `--identities people.json` to map handles to one person.

## Results

22 questions, 24 scored turns (the two clarify questions are scored again after the user picks a name), 3,032 messages, MiniLM embeddings (`all-MiniLM-L6-v2`). Reproduce with `ftt eval --ablate`.

| Configuration | Recall@10 | Complete@10 | MRR | nDCG@10 | Answer acc. | Status acc. | Leaks | p50 ms |
|---|---|---|---|---|---|---|---|---|
| BM25 only | 0.49 | 0.31 | 0.56 | 0.45 | 0.69 | 0.68 | 0 | 22 |
| Embeddings only | 0.53 | 0.38 | 0.47 | 0.41 | 0.69 | 0.68 | 0 | 53 |
| Hybrid (RRF) | 0.60 | 0.50 | 0.60 | 0.53 | 0.69 | 0.73 | 0 | 42 |
| + reranker | 0.70 | 0.50 | 0.78 | 0.65 | 0.88 | 0.77 | 0 | 42 |
| + filters and name resolution | 0.76 | 0.56 | 0.81 | 0.73 | 0.89 | 0.92 | 0 | 48 |
| + evidence expansion (full) | **0.89** | **0.83** | 0.79 | **0.79** | **0.89** | **0.92** | **0** | 53 |

The full system also scores citation precision 0.87, abstention accuracy 1.00 (4 of 4, including the private DM asked about by an outsider), clarify accuracy 1.00 and p95 latency 85 ms. *Complete@10* is the share of questions where **every** gold message is in the top 10, which is what cross-app questions need. Expansion moves it from 0.56 to 0.83. With the LSA fallback embedder (no model download), the full system reaches Recall@10 0.84 and status accuracy 0.88.

By question type, full system:

| Type | n | Status acc. | Recall@10 | Answer acc. |
|---|---|---|---|---|
| single app | 4 | 1.00 | 1.00 | 1.00 |
| cross app | 2 | 1.00 | 0.67 | 1.00 |
| supersession (value changed) | 3 | 1.00 | 1.00 | 1.00 |
| temporal ("last month") | 2 | 1.00 | 1.00 | 1.00 |
| name resolved without asking | 2 | 1.00 | 1.00 | 1.00 |
| ambiguous name (should ask) | 2 | 1.00 | n/a | n/a |
| after the user picks a name | 2 | 1.00 | 1.00 | 1.00 |
| permissions | 2 | 1.00 | 1.00 | 1.00 |
| unanswerable | 3 | 1.00 | n/a | n/a |
| **paraphrase** | 2 | **0.00** | 0.38 | 0.00 |

**What does not work yet:**

- **Paraphrases fail.** "What revenue goal did we agree on for the fourth quarter?" and "which observability tool did priya and i go with?" share almost no words with the messages ("Q4 number", "Grafana Cloud"). MiniLM similarity is too low to clear the abstain threshold, so the system says it does not know rather than guess. A stronger embedder, query expansion, or Part A's topic nodes are the candidates to fix this.
- **The test set is small, and the thresholds were set by hand on it.** 22 questions are enough to catch regressions and compare configurations, not to claim accuracy. The abstain thresholds and the name margin need a held-out split before any number here is quoted as a result.
- **Cross-app recall is 0.67.** The offsite question finds Marcus's email and his first iMessage. It misses the two iMessage replies where the new date was actually agreed ("how about the 12th?", "12th works for me"), because they never mention the offsite. This is the kind of gap a decision graph should close.
- **Synthetic text is cleaner than real chat.** No typos, emoji or forwarded email chains yet.

## Stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| Keyword index | SQLite FTS5 (porter stemming) |
| Vectors | NumPy matrix: MiniLM via sentence-transformers, or TF-IDF + SVD (LSA) with no download |
| Fusion and rerank | Reciprocal rank fusion, feature reranker (optional cross-encoder: `--rerank cross`) |
| Answers | Extractive by default; optional Claude (`claude-opus-5-6`) with structured output |
| API and UI | FastAPI, one static page with no build step |
| Demo deploy | Dockerfile and `cloudbuild.yaml` for Cloud Run (synthetic data, LSA) |

For Claude answers, run `pip install -e ".[llm]"`, then authenticate with `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`. `claude-opus-5-6` requires 30-day data retention on your Anthropic org; set `FTT_CLAUDE_MODEL` to use another model.

## Project layout

```
ftt/contracts.py   shared schema and the GraphProvider interface for Part A
ftt/synth.py       synthetic workspace and gold questions
ftt/loaders/       Slack export, Gmail mbox, iMessage chat.db
ftt/store.py       SQLite index, vectors, ACL, memory
ftt/query.py       question parsing
ftt/retrieve.py    BM25, dense, RRF
ftt/rerank.py      feature reranker
ftt/expand.py      thread, cross-app and graph evidence
ftt/answer.py      extractive and Claude answerers, verifier
ftt/pipeline.py    the engine and the ablation configurations
ftt/evaluate.py    metrics and tables
ftt/web/           FastAPI app and the UI page
```

## Roadmap

- [x] Shared contracts, synthetic data and gold questions
- [x] Loaders for Slack, Gmail and iMessage exports
- [x] BM25, embeddings and hybrid fusion
- [x] Reranking
- [x] Query parsing, name resolution and clarifying questions
- [x] Permission-aware retrieval (zero leaks in every configuration)
- [x] Evidence expansion across threads and apps
- [x] Cited answers, verifier and abstention
- [x] Memory for name choices
- [x] Eval harness with ablations and per-type tables
- [x] Web UI with citations and a cross-app evidence timeline
- [ ] Held-out question split and a larger test set
- [ ] Paraphrase recall (stronger embeddings, query expansion)
- [ ] Part A: entity resolution, decision and claim extraction, supersession graph
- [ ] Graph vs. plain retrieval comparison, per question type
- [ ] Hosted demo

## Privacy

Everything runs locally. Message data and indexes live under `data/`, which is git-ignored, and are never committed. The iMessage loader opens a *copy* of `chat.db` read-only. With the default extractive answerer, nothing leaves your machine. With `--answerer claude`, only the retrieved snippets for that one question are sent to the API. The synthetic dataset lets you try the whole system without touching real messages.
