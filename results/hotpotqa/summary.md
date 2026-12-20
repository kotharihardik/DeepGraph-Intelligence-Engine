## hotpotqa — 200 questions (same questions for every system)

| System | EM | F1 | Acc | SP-F1 | SP-para-F1 | Joint-F1 | Both-gold@2 | Grounded | Halluc.↓ | Cite-prec | s/q |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LLM closed-book | 19.0 ±5.3 | 25.9 ±5.6 | 21.5 ±5.5 | – | – | – | – | – | – | – | 1.6 |
| BM25 RAG | 51.0 ±6.8 | 61.5 ±5.9 | 55.5 ±6.5 | 53.7 | 71.2 | 36.3 | 43.0 | 86.0 | 12.5 | 66.1 | 12.4 |
| Dense+rerank RAG | 49.0 ±7.0 | 65.0 ±5.6 | 57.5 ±6.5 | 72.7 | 86.0 | 50.9 | 68.0 | 89.5 | 10.0 | 74.6 | 11.8 |
| GraphFusion w/o graphs | 51.0 ±6.8 | 66.4 ±5.6 | 58.0 ±6.8 | 74.7 | 87.8 | 53.1 | 74.0 | 90.5 | 9.0 | 74.1 | 16.0 |
| **GraphFusion (ours)** | 54.0 ±6.8 | 68.7 ±5.5 | 61.0 ±6.8 | 76.3 | 89.2 | 56.1 | 76.5 | 91.0 | 8.5 | 74.6 | 15.5 |

All numbers are percentages; `±` is the half-width of the 95% bootstrap CI.

### Paired bootstrap: GraphFusion minus system (Δ points, p-value)

| System | em | f1 | acc | llm_judge | sp_f1 | joint_f1 | hallucination |
|---|---|---|---|---|---|---|---|
| LLM closed-book | +35.0 (p=0.000) | +42.8 (p=0.000) | +39.5 (p=0.000) | – | – | – | – |
| BM25 RAG | +3.0 (p=0.418) | +7.1 (p=0.029) | +5.5 (p=0.128) | – | +22.6 (p=0.000) | +19.8 (p=0.000) | -4.0 (p=0.103) |
| Dense+rerank RAG | +5.0 (p=0.027) | +3.6 (p=0.079) | +3.5 (p=0.161) | – | +3.7 (p=0.007) | +5.2 (p=0.004) | -1.5 (p=0.442) |
| GraphFusion w/o graphs | +3.0 (p=0.101) | +2.3 (p=0.153) | +3.0 (p=0.101) | – | +1.6 (p=0.116) | +3.0 (p=0.019) | -0.5 (p=0.827) |

### By question type (EM / F1 / SP-F1)

| System | bridge | comparison |
|---|---|---|
| LLM closed-book | 11.6 / 18.5 (n=164) | 52.8 / 59.3 (n=36) |
| BM25 RAG | 45.1 / 57.5 / 51.5 (n=164) | 77.8 / 79.6 / 63.6 (n=36) |
| Dense+rerank RAG | 43.3 / 61.5 / 69.6 (n=164) | 75.0 / 81.1 / 86.4 (n=36) |
| GraphFusion w/o graphs | 44.5 / 62.5 / 72.8 (n=164) | 80.6 / 84.2 / 83.4 (n=36) |
| **GraphFusion (ours)** | 48.8 / 65.8 / 74.6 (n=164) | 77.8 / 81.4 / 84.1 (n=36) |

### Error taxonomy (share of all questions)

- LLM closed-book: reasoning/reading error (grounded but wrong) 78.5%, correct 21.5%
- BM25 RAG: retrieval_miss 29.5%, correct 55.5%, reasoning/reading error (grounded but wrong) 11.5%, hallucinated (answer not in context) 3.5%
- Dense+rerank RAG: correct 57.5%, reasoning/reading error (grounded but wrong) 22.0%, hallucinated (answer not in context) 5.5%, retrieval_miss 15.0%
- GraphFusion w/o graphs: correct 58.0%, reasoning/reading error (grounded but wrong) 23.5%, hallucinated (answer not in context) 6.5%, retrieval_miss 12.0%
- **GraphFusion (ours)**: correct 61.0%, reasoning/reading error (grounded but wrong) 23.0%, hallucinated (answer not in context) 5.5%, retrieval_miss 10.5%

GraphFusion confidence calibration: AUROC 0.650, ECE 0.069
