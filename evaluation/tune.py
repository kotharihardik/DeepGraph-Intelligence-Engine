"""Grid search of retriever weights on the *tune* split (never the eval split).

Objective: mean of chain_both (both gold paragraphs in the 2-paragraph chain)
and sp_f1 - i.e. the retrieval quantities the reader depends on.

    python -m evaluation.tune --num 100
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import datasets, metrics  # noqa: E402
from evaluation.retrieval_eval import score_example  # noqa: E402
from parser.retriever import GraphFusionRetriever, RetrieverConfig  # noqa: E402

GRID = {
    "w_ppr": [0.0, 0.25, 0.5, 1.0],
    "entity_seed_mass": [0.3, 0.6],
    "damping": [0.5],
    "link_bonus": [0.0, 0.4],
}
SP_THRESHOLDS = [0.2, 0.35, 0.5, 0.65, 0.8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--num", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(datasets.ROOT, "results", "tuning", "grid.json"))
    args = ap.parse_args()
    exs = datasets.split(datasets.load(args.dataset), args.num, args.seed, "tune")
    base = GraphFusionRetriever(RetrieverConfig())
    t0 = time.time()
    indexed = []
    for ex in exs:
        doc = datasets.to_document(ex)
        indexed.append((ex, doc, base.index(doc)))
    print(f"indexed {len(exs)} docs in {time.time() - t0:.0f}s", flush=True)

    keys = list(GRID)
    results = []
    for values in itertools.product(*(GRID[k] for k in keys)):
        params = dict(zip(keys, values))
        if params["w_ppr"] == 0.0 and (params["entity_seed_mass"], params["damping"]) != (0.3, 0.5):
            continue  # PPR params are irrelevant when PPR has zero weight
        r = GraphFusionRetriever(replace(RetrieverConfig(), **params))
        r.reranker, r.embedder, r._ce_cache = base.reranker, base.embedder, base._ce_cache
        rows, sp_by_t = [], {t: [] for t in SP_THRESHOLDS}
        for ex, doc, idx in indexed:
            res = r.retrieve(idx, ex.question)
            rows.append(score_example(ex, doc, res))
            for t in SP_THRESHOLDS:
                r.cfg.sp_threshold = t
                sp = r._supporting(doc, res.chain, res.sentence_scores, res.ce_prob)
                pred = {(doc.sentences[s].pid, doc.sentences[s].idx) for s in sp}
                sp_by_t[t].append(metrics.sp_metrics(pred, ex.sp_sents)["sp_f1"])
        m = {k: metrics.mean(x[k] for x in rows) for k in rows[0]}
        best_t = max(SP_THRESHOLDS, key=lambda t: metrics.mean(sp_by_t[t]))
        m["best_sp_threshold"] = best_t
        m["best_sp_f1"] = metrics.mean(sp_by_t[best_t])
        m["objective"] = 0.5 * m["chain_both"] + 0.5 * m["best_sp_f1"]
        results.append({"params": params, "metrics": m})
        print(f"{params}  chain_both={m['chain_both']:.3f} both@2={m['para_both@2']:.3f} "
              f"sp_f1={m['best_sp_f1']:.3f}@{best_t}  obj={m['objective']:.3f}  "
              f"[{time.time() - t0:.0f}s]", flush=True)
    results.sort(key=lambda x: x["metrics"]["objective"], reverse=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"num": args.num, "grid": GRID, "results": results}, open(args.out, "w"), indent=1)
    print("\nBEST:", results[0])


if __name__ == "__main__":
    main()
