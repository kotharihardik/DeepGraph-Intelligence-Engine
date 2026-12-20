# Audit of the original system (v1)

The v1 code is preserved unchanged in [`baselines/legacy_v1/`](../baselines/legacy_v1/) so every
point below can be checked, and so v1 can be re-run on the same questions as v2.
Line numbers refer to files in that folder.

## A. Evaluation protocol — the reported numbers were not comparable to anything

| # | Problem | Where | Consequence | Fix in v2 |
|---|---|---|---|---|
| A1 | Benchmark run on the HotpotQA **train** split | `hotpot_dataset.py:211` (`hotpot_train_v1.1.json`) | Not the split the literature reports on, so 41% EM could not be put next to any published number | Official **dev distractor** split (7,405 q) |
| A2 | Sample stratified 1/3 easy, 1/3 medium, 1/3 hard and 50/50 bridge/comparison | `hotpot_dataset.py:269-280` | The real dev distribution is 100% "hard" and ~80% bridge. The saved 20-question run was 55% comparison | Uniform random sample from dev, natural distribution, per-type breakdown reported |
| A3 | Tiny samples reported as results (1, 3, 6, 20 questions; "EM 100%" on 1 question in `combined_analysis.txt`) and no uncertainty | `results/legacy_v1_reported/` | Differences between systems were noise | 200 HotpotQA + 150 MuSiQue questions, 95% bootstrap CIs, paired bootstrap tests |
| A4 | No supporting-fact metrics, although HotpotQA ships gold supporting facts and the project's pitch is *traceable* QA | – | The main claim (faithful evidence) was never measured | SP-EM/F1, Joint-EM/F1, citation precision |
| A5 | No hallucination/faithfulness or semantic metrics | – | Could not tell a paraphrased-correct answer from a fabricated one | Grounded rate, hallucination rate, NLI faithfulness, SAS, LLM-judge |
| A6 | Graph system used an extractive reader; LLM baselines used Llama-3 with a different prompt | `evaluation/llm/*` vs `parser/answer_selector.py` | "Graph vs LLM" mixed reader quality with retrieval quality | All systems share one reader, prompt and post-processing; only the context differs |
| A7 | Naive-RAG BM25 tokenised with `question.lower().split()` | `evaluation/llm/naive_rag.py:159` | Tokens keep punctuation (`"nationality?"`), so the baseline was handicapped | Shared regex tokeniser + stop-words |
| A8 | Hyper-parameters (thresholds, ~15 fusion weights) set by hand while looking at the evaluation questions | `parser/enhanced_reasoner.py:720-731` | Optimistic bias | Weights z-scored and tuned on a **disjoint tune split** (`evaluation/tune.py`) |

## B. Metric bugs

| # | Problem | Where |
|---|---|---|
| B1 | F1 gave 0.6/0.6 partial credit when prediction and gold share **no tokens** but one is a substring of the other | `parser/evaluator.py:62-67` |
| B2 | Any two numbers within 1% scored F1 = 1.0 ("1990" vs "1991") | `parser/evaluator.py:70-79` |
| B3 | `substring_match("", gold)` returned 1.0 because `"" in gold` is always true | `parser/evaluator.py:100` |
| B4 | Yes/no answers got partial F1 ("yes it is" vs "yes" = 0.67); the official script gives 0 | `hotpot_dataset.py:98-109` |
| B5 | `select_answer` returns 2 values on one path and 3 on the others (would raise on unpack) | `parser/answer_selector.py:104` |

All are covered by `tests/test_metrics.py`.

## C. Pipeline bugs

| # | Problem | Where | Consequence |
|---|---|---|---|
| C1 | The KG produced **0 nodes for every question** in both saved runs (silent spaCy-model fallback) | `results/legacy_v1_reported/hotpot_all_qa_output.txt` ("KG: 0 nodes 0 edges" ×20) | The reported "3-graph" numbers were effectively 2-graph numbers |
| C2 | The HotpotQA runner never called `add_structural_edges()` or `add_kg_edges()` | `hotpot_dataset.py:425-445` | DRG had only semantic edges; KG was never fused with the DRG in evaluation |
| C3 | Evidence-chain nodes are **DRG sentence ids** but were appended to the list of **span ids** | `parser/enhanced_reasoner.py:798-801` | Unrelated spans (whatever span had that integer id) were injected as evidence |
| C4 | Span ids collide after de-duplication: inner ids advance for every span, the outer counter only for kept spans | `parser/span_extractor.py:301-327` | Later spans overwrite earlier nodes in the span graph |
| C5 | Discourse markers matched as raw substrings ("and" in "England", "so" in "Sony", "no" in "know") | `parser/span_graph.py:255` | Nearly every span tagged; 1,389 edges for 120 spans in one item |
| C6 | Models re-loaded **per question**: BART-large-MNLI + Flan-T5 (question processor), cross-encoder, spaCy-trf ×2 | `parser/enhanced_reasoner.py:65,77`; `hotpot_dataset.py:414,437` | ~55 s per question |
| C7 | Betweenness centrality (O(V·E)) on the span graph for every question | `parser/enhanced_reasoner.py:201` | Slow, and centrality is query-independent so it mostly adds noise |
| C8 | MMR "diversity" used the centroid of the retrieved spans as the query | `parser/enhanced_reasoner.py:531` | Diversification ignored the question |
| C9 | BGE embeddings used without BGE's query instruction | `parser/enhanced_reasoner.py:218` | Documented quality loss for BGE retrieval |
| C10 | Score fusion summed raw cosine, min-max BM25, raw PageRank (~1e-3) and raw betweenness with fixed weights | `parser/enhanced_reasoner.py:720-731` | Weights do not mean what they say; scales differ by 100x |

## D. Methodology problems

* **Comparison questions were answered by ~200 lines of regex rules** (`hotpot_dataset.py:484-647`):
  default "no" when unsure (lines 610, 642-644), "KG vote" by counting the words *not/no/never*
  in triples, and ties broken by which entity had more retrieved text (line 625). This is
  dataset-specific rule fitting, not reasoning, and does not transfer to other documents.
* **Question decomposition** with Flan-T5-base and zero-shot type classification with BART-MNLI
  added ~2 GB of models and seconds per question; the generated sub-questions were not evaluated.
* The KG was used only through regex string matches against KG node names; there was no
  graph algorithm that actually *propagated* information across the three graphs.

## What v2 keeps

The three-graph architecture — sentence-level **Document Reasoning Graph**, fine-grained
**Span Graph**, and **Knowledge Graph** of triples — is kept as the core. v2 fixes how the
graphs are built, aligns them through shared entity ids, fuses them into one heterogeneous
graph, and makes retrieval actually run *on* that graph (Personalized PageRank + graph-linked
multi-hop chains). See the main README for the method and the measured effect of each graph.
