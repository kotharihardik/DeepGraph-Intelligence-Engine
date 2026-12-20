# GraphFusion — multi-hop, evidence-cited document QA over three fused graphs

GraphFusion answers questions about a document collection (a PDF, or the paragraphs of a
multi-hop benchmark) and returns **the answer, the sentences that support it, and the graph
path that connects them**. It builds three graphs over the document, fuses them into one
heterogeneous graph, and retrieves evidence *on* that graph before a local LLM reads it.

> v2 is a rewrite of the course-project version (v1, preserved in `baselines/legacy_v1/`).
> What was wrong with v1 and why each change was made: [`docs/v1_audit.md`](docs/v1_audit.md).
> How to defend the design and the numbers: [`docs/DEFENSE.md`](docs/DEFENSE.md).

<!-- RESULTS -->

## Architecture

```mermaid
flowchart LR
    D[Document<br/>paragraphs → sentences] --> N[one spaCy pass<br/>NER · noun chunks · deps]
    N --> EI[Entity index<br/>canonical ids · title links · aliases]
    subgraph G[Three graphs, shared ids]
      DRG[1 · Document Reasoning Graph<br/>sentences: next · same-paragraph ·<br/>title-link · entity-overlap · semantic kNN]
      SG[2 · Span Graph<br/>spans + entities: in-sentence ·<br/>refers-to · about · co-occurs]
      KG[3 · Knowledge Graph<br/>subject–relation–object triples<br/>with sentence provenance]
    end
    EI --> DRG & SG & KG
    DRG & SG & KG --> F[Fused heterogeneous graph]
    Q[Question] --> H1[hop 1: BGE dense + BM25 → cross-encoder]
    Q --> QE[question entities]
    F --> PPR[Personalized PageRank<br/>seeds: question entities + top sentences]
    QE --> PPR
    H1 --> PPR
    PPR --> C[multi-hop beam over paragraph chains<br/>query reformulation · bridge-entity PPR ·<br/>graph-link bonus]
    C --> R[LLM reader, JSON:<br/>answer + cited sentence ids]
    R --> P[deterministic post-processing<br/>yes/no · option snap · span snap]
    P --> O[answer · supporting sentences · graph path · confidence]
```

### The three graphs (the core, kept from v1 and rebuilt)

| Graph | Nodes | Edges | Role in reasoning |
|---|---|---|---|
| **DRG** (`parser/drg_graph.py`) | sentences `S<sid>` | `next`, `same_paragraph`, `title_link` (sentence mentions another paragraph's title — the hyperlink analogue), `entity_overlap` (specificity-weighted), `semantic` (mutual kNN) | document structure + cross-paragraph bridges |
| **Span Graph** (`parser/span_graph.py`) | spans `P<n>` (entities, values, noun chunks) + canonical entities `E:<name>` | `in_sentence`, `refers_to`, `about` (title entity → its paragraph: implicit coreference), `co_occurs` | entity layer; answer candidates for span snapping |
| **Knowledge Graph** (`parser/knowledge_graph.py`) | entities `E:<name>` (same ids as Span Graph) | relation triples from the dependency parse, each with **sentence provenance**; pronoun subjects resolved to the title entity | relational multi-hop paths that can always be cited |

Because the Span Graph and KG share entity ids and both link back to DRG sentence ids, the
union of the three graphs *is* the fused graph (`parser/graph_fusion.py`) — no fuzzy
cross-graph matching.

### Retrieval on the fused graph (`parser/retriever.py`)

1. **Hop 1.** BGE-base dense (with BGE's query instruction) + BM25 candidate pool →
   BGE-reranker cross-encoder.
2. **Graph propagation.** Personalized PageRank over the fused graph, seeded by the question's
   entities (weighted by specificity = inverse paragraph frequency) and the top sentences —
   the HippoRAG idea (Gutiérrez et al., NeurIPS 2024) applied to a document graph. Mass flows
   *question entity → KG relation / co-occurrence → bridge entity → sentences about it*.
3. **Multi-hop chain search.** Beam search over paragraph chains: each hop reformulates the
   query with the evidence already chosen, re-seeds PPR with the **bridge entities** found in
   it, and adds a bonus to paragraphs the graph links to the chain (title link / shared entity).
4. Signals are z-scored per question and combined; weights were tuned on a **tune split that is
   disjoint from the evaluation split** (`evaluation/tune.py`).

### Reader (`parser/reader.py`)

A local Llama-3-8B (Ollama, temperature 0) sees only the chosen paragraphs with numbered
sentences and returns `{"reasoning", "answer", "evidence": [ids]}`. The cited ids are the
supporting-fact prediction. Deterministic post-processing: exact `yes`/`no` for yes/no
questions, snap to one of the options for "X or Y" questions, and snap a paraphrased answer to
the closest Span-Graph span of the evidence. Without Ollama the app falls back to an extractive
SQuAD2 reader.

<!-- METRICS -->

<!-- REPRO -->
