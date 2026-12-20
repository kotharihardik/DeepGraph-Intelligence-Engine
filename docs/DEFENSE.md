# Defending GraphFusion in an interview

Short, honest answers to the questions this project invites. Numbers refer to the tables in
the README (all on the official HotpotQA **dev** split / MuSiQue-Ans **dev**, same questions
for every system, 95% bootstrap CIs, paired bootstrap tests).

## 1. "What problem does it solve, and why graphs?"

Multi-hop questions ("Which city was the director of film X born in?") need two facts that sit
in different paragraphs and share only a *bridge entity* (the director). Similarity search on
the question finds the first fact but often not the second, because the second paragraph never
mentions the film. Graphs make the bridge explicit: the KG relation (film) -[directed by]->
(person), the DRG title-link from the film paragraph to the person's paragraph, and the Span
Graph's entity node connect the two. Personalized PageRank seeded from the question's entities
walks that connection; the chain search then re-queries with the bridge entity.

Second goal: **traceability**. Every answer comes with the sentences it used (citations) and the
graph path that justified fetching them; we measure whether those citations are the gold
supporting facts (SP-F1, citation precision) and whether the answer is actually in them
(grounded / hallucination / NLI faithfulness).

## 2. "Why three graphs — isn't that over-engineered?"

Each graph carries a different kind of link, and the ablation table measures each one's
contribution (remove one graph, keep everything else). They are not three separate retrieval
systems: they share node ids, so they fuse into one graph and a single PPR runs over it.

* DRG — structure (sentence order, paragraph membership) and cross-paragraph links.
* Span Graph — entity mentions, including implicit ones (`about` edges: a sentence inside the
  "Scott Derrickson" article is about him even if it says "He").
* KG — typed relations with provenance, which is what lets a hop be explained as
  `(film) -[directed by]-> (person)` and still be cited as a sentence.

If an ablation shows a graph does not help on a dataset, the README says so; the claim is only
what the numbers support.

## 3. "Why is the LLM not doing everything? Why not just give it all paragraphs?"

That baseline is in the table ("LLM + all paragraphs"). Retrieval matters because (a) real
documents do not fit in an 8B model's context, (b) distractor paragraphs measurably hurt small
models, and (c) without retrieval there is no explicit evidence chain to show the user. The same
reader, prompt and post-processing are used for every context-based system, so differences are
due to context selection only.

## 4. "How do you know the improvement is not noise?"

* Same questions for all systems; sample drawn uniformly from the official dev split.
* 95% bootstrap confidence intervals on every headline metric.
* Paired bootstrap test (10k resamples) for GraphFusion minus each baseline, per metric.
* Hyper-parameters tuned on a tune split disjoint from the eval split (no test-set tuning).
* v1 was re-run on the same dev questions, so before/after is like-for-like.

Limitation to state upfront: n = a few hundred questions, not the full 7,405, so CIs are a few
points wide; differences smaller than that are reported as not significant.

## 5. "Why these metrics?"

| Metric | Why it is there |
|---|---|
| EM / F1 (official HotpotQA script) | comparability with the literature |
| Acc (cover-EM) | LLMs answer correctly but verbosely ("in Denver, Colorado"); EM under-counts that |
| LLM-judge, SAS | semantic correctness ("US" vs "United States"); a judge that never sees the system's context, and a cross-encoder STS score as a model-free-of-generation check |
| SP-F1, Joint-F1 | does the system cite the *right* sentences — the explainability claim |
| Grounded / Hallucination | is the answer string actually in the evidence; hallucination = wrong **and** not in the evidence |
| NLI faithfulness | does the cited evidence entail "the answer to Q is A" (DeBERTa-v3 NLI) |
| AUROC / ECE | can the confidence score be used to abstain |
| Error taxonomy | splits errors into retrieval miss / hallucination / reasoning error, which tells you what to fix next |

Known metric caveats: the LLM judge is Llama-3 (same family as the reader) — it only sees
question, gold and prediction, and exact matches bypass it; NLI on yes/no answers is weaker
than on span answers.

## 6. "Why these models?"

Everything had to run on an 8 GB M2 laptop next to a local 8B LLM: BGE-base embeddings,
BGE-reranker-base cross-encoder, spaCy `en_core_web_sm`, Llama-3-8B-Q4 in Ollama. All are
loaded once per process (v1 re-loaded several large models per question — ~55 s/question).

## 7. "What did you find wrong in the original version?"

See `docs/v1_audit.md`. Headline items: evaluated on the train split with a skewed
difficulty/type mix; a lenient custom F1 (partial credit with zero token overlap, 1% numeric
tolerance); the KG had 0 nodes in every saved run; the evaluation path never fused the KG with
the DRG; sentence ids were mixed into span-id lists; ~200 lines of regex rules answered
comparison questions.

## 8. "What would you do next?"

* Train a small paragraph-pair scorer on HotpotQA train (supervised beam retrieval) — currently
  everything is zero-shot.
* Replace dependency-parse triples with LLM-extracted triples (better recall on long sentences).
* Abstention: use the calibrated confidence to answer "not in the document".
* Larger evaluation (full dev) on a GPU.
