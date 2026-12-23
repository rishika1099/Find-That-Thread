# Contracts between Part A (graph) and Part B (retrieval and product)

Everything both halves share lives in [`ftt/contracts.py`](../ftt/contracts.py). This page explains the parts the other half depends on. Change a contract in its own small PR so both sides see it.

## Messages and people

`Message` is the one schema every loader produces and every stage reads.

| Field | Meaning |
|---|---|
| `msg_id` | Stable and unique across apps, e.g. `slack:#planning:1792000000.0001`, `gmail:<message-id>`, `imessage:812` |
| `source` | `slack`, `gmail` or `imessage` |
| `thread_id` | Slack thread root, email `References` root, or the iMessage chat |
| `author_id`, `participants` | Person ids from `Identity`, not raw handles |
| `ts` | Naive local `datetime` |
| `text` | Body with quoted replies removed |
| `reply_to` | Parent `msg_id` if known |
| `acl` | Who may see it. Empty means "the participants" (`Message.allowed()`) |
| `container` | Human label: channel name, email subject or chat name |

`Identity` is one person: `person_id`, `display_name`, `handles` per app, `aliases` and `org`. Loaders key people by the handle they see. Linking one person's handles across apps is Part A's entity resolution. Until it lands, `ftt ingest --identities people.json` applies a hand-written mapping.

## What Part B asks of the graph

```python
class GraphProvider(Protocol):
    def search_nodes(self, query: ParsedQuery, allowed_msg_ids: set[str], k: int) -> list[tuple[GraphNode, float]]: ...
    def expand(self, seed_msg_ids: list[str], query: ParsedQuery, allowed_msg_ids: set[str]) -> list[GraphEdge]: ...
```

- **`search_nodes`** returns the decision, claim or topic nodes that match the question. Retrieval fuses each node's `msg_ids` (its provenance) as one more ranked list next to BM25 and dense search (`Engine.graph_lists`). A node with no provenance contributes nothing: every answer must still cite messages.
- **`expand`** returns edges from the top retrieved messages to related ones, such as `proposes`, `confirms`, `supersedes` or `follows_up`. The expander adds each edge's `dst_msg` as evidence, scored just below its seed and scaled by `weight`.
- **Supersession.** Set `GraphNode.valid_to` and `superseded_by` when a later message replaces a value. Today the answerer infers "latest decided message wins"; the graph makes that explicit.

## Rules both sides keep

1. **Access first.** Both calls receive `allowed_msg_ids`. Part B also drops anything outside it after the call, so a provider bug cannot leak a message. `tests/test_pipeline.py` checks this with a fake graph that tries to return a private DM.
2. **Graph output adds evidence, never filters it.** A weak graph can only add candidates; it cannot hide a message retrieval found.
3. **Provenance or it did not happen.** Every node and edge points at real `msg_id`s.
4. **Deterministic for a fixed index**, so the eval is repeatable.

## How to test a graph against the baseline

```python
from ftt.evaluate import by_category, run, summarize
from ftt.pipeline import Config

rows = run(store, questions, Config(name="graph"), graph=MyGraph(...))
print(summarize(rows))
print(by_category(rows))
```

Compare against the same call without `graph=`. The project's question is where the graph helps, per question type (cross-app, supersession, ambiguous names), not whether it wins on average.
