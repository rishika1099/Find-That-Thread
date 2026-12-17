# Find That Thread

**Ask where a conversation happened. Get the answer, with citations, across Slack, Gmail and iMessage.**

```
> where did alex and i decide on the Q4 number?

Which Alex? (1) Alex Chen, Finance  (2) Alex Rivera, Design
> 1

You and Alex Chen settled on $2.4M for Q4 on Oct 14. It was proposed in Slack
and confirmed by email the next morning.

  [1] Slack  #planning  Oct 14, 4:12 PM  Alex Chen: "can we lock 2.4 for Q4?"
  [2] Gmail  "Re: Q4 targets"  Oct 15, 9:03 AM  Alex Chen: "Confirming 2.4M as discussed"
```

Decisions get made in whatever app happens to be open. A week later nobody remembers if it was a Slack thread, an email or a text. Every app has its own search, and none of them understands "alex and i" or "the Q4 number". Find That Thread indexes all three into one place and answers questions about past conversations in plain language, citing the exact messages it used.

> **Status:** in active development as a capstone project. The pipeline and evaluation below are the design; see the [roadmap](#roadmap) for what is built.

## How it works

```mermaid
flowchart LR
    A[Slack] --> N[Normalize]
    B[Gmail] --> N
    C[iMessage] --> N
    N --> E[Entity layer<br/>NER + identity graph]
    E --> I[(Index<br/>BM25 + vectors)]
    Q[Question] --> P[Query parser]
    P --> R[Hybrid retrieval<br/>+ ACL filter]
    I --> R
    R --> RR[Cross-encoder rerank]
    RR --> G[Answer with citations<br/>or abstain]
    M[(Memory<br/>aliases, past resolutions)] <--> P
```

1. **Ingest and normalize.** Every source is mapped to one schema: `msg_id, source, thread_id, author_id, participants, ts, text, reply_to, acl`. Messages are chunked as windows of a thread (a message plus its neighbors), since a single message like "ok works for me" means nothing alone.
2. **Entity layer.** An NER model tags people, money amounts and dates. An identity graph links one person's email, Slack handle and phone number, so "Alex" in a text and `alex.chen@` in an email are the same node.
3. **Query parsing.** An LLM turns the question into structured filters: `{people, time_hint, topic, intent}`. Ambiguous names are resolved by how often and how recently you talk to each candidate and how well the topic matches, and the system asks when it is still unsure.
4. **Hybrid retrieval.** Keyword search (BM25) catches exact terms like "Q4" and "2.4M". Embedding search catches paraphrases like "the budget figure". Results are merged with reciprocal rank fusion and narrowed by participant, date and source.
5. **Reranking.** A cross-encoder rescores the top 50 candidates against the question and keeps the best 8.
6. **Answer.** An LLM writes the answer and must cite message IDs for every claim. If the evidence is not there, it says so instead of guessing.
7. **Permissions.** Access rules are applied *before* retrieval, so a message the current user cannot see is never a candidate, never reranked and never shown to the model.
8. **Memory.** Resolved aliases, past answers ("the Q4 thing" points to a thread found before) and user corrections are saved and feed back into the identity graph.

## Data

Real inboxes cannot be shared or used as a benchmark, so the main dataset is **synthetic with known answers**:

- About 5 personas and 15 to 20k messages over 6 months, written by an LLM from a scripted storyline of decisions, revised numbers and reschedules. Every question in the test set has a known correct set of messages.
- Hard cases are built in on purpose: two people named Alex, nicknames, one person under three different handles, threads that move between apps ("let's take this to email"), and typos.

Loaders for real exports (iMessage `chat.db`, Gmail Takeout mbox, Slack export JSON) map into the same schema, so the system can run on your own data locally.

## Evaluation

| What | How |
|---|---|
| Test set | 150 to 200 questions with gold message IDs, generated from the storyline and hand-checked. Categories: single-app, cross-app, ambiguous name, time-based ("last month"), paraphrase with no shared keywords, unanswerable. |
| Retrieval | Recall@k, MRR, nDCG@10 |
| Answers | Citation precision, answer correctness (LLM judge, checked against a hand-labeled subset), abstention accuracy |
| Safety | Permission leakage: asking as user B must never cite user A's private messages. Target is zero. |
| Speed | End-to-end latency, p50 and p95 |

**Ablations** measure what each piece adds:

| Configuration | Recall@10 | nDCG@10 | Answer acc. |
|---|---|---|---|
| BM25 only | TBD | TBD | TBD |
| Embeddings only | TBD | TBD | TBD |
| Hybrid (RRF) | TBD | TBD | TBD |
| + reranker | TBD | TBD | TBD |
| + entity filters | TBD | TBD | TBD |
| + query parsing | TBD | TBD | TBD |

## Stack

| Layer | Choice |
|---|---|
| Language | Python |
| Keyword index | SQLite FTS5 |
| Vector index | LanceDB |
| Embeddings | sentence-transformers (bge / e5) |
| Reranker | bge-reranker-v2 |
| NER | GLiNER |
| LLM (parsing, answers) | Claude |
| API / UI | FastAPI, Streamlit |

## Roadmap

- [ ] Schema, storyline and synthetic data generator
- [ ] Ingest pipeline and BM25 baseline
- [ ] Evaluation harness and test set
- [ ] Embedding search and hybrid fusion
- [ ] Cross-encoder reranking
- [ ] NER, identity graph and query parsing
- [ ] Cited answers and abstention
- [ ] Permission-aware retrieval
- [ ] Memory (aliases, past resolutions, corrections)
- [ ] UI and demo
- [ ] Real-data loaders (iMessage, Gmail, Slack exports)
- [ ] Ablations and error analysis

## Privacy

Everything runs locally. Message data and indexes stay on your machine and are never committed to this repo. The only data that leaves the machine is the retrieved snippets sent to the LLM to write an answer, and the synthetic dataset can be used to try the whole system without touching real messages.
