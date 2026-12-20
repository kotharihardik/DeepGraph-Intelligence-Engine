"""Retrieval-only evaluation (no LLM): fast, used for tuning and ablations.

    python -m evaluation.retrieval_eval --dataset hotpotqa --part tune --num 150
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import datasets, metrics  # noqa: E402
from parser.retriever import GraphFusionRetriever, RetrieverConfig  # noqa: E402

ABLATIONS: Dict[str, Dict] = {
    "graphfusion": {},
    "no_kg": {"use_kg": False},
    "no_span": {"use_span": False},
    "no_drg": {"use_drg": False},
    "no_graph": {"use_drg": False, "use_span": False, "use_kg": False},
    "no_chain": {"use_chain": False},
    "no_graph_no_chain": {"use_drg": False, "use_span": False, "use_kg": False, "use_chain": False},
    "dense_only": {"use_drg": False, "use_span": False, "use_kg": False, "use_chain": False,
                   "use_rerank": False, "w_bm25": 0.0},
    "bm25_only": {"use_drg": False, "use_span": False, "use_kg": False, "use_chain": False,
                  "use_rerank": False, "w_dense": 0.0},
}


def score_example(ex, doc, res) -> Dict[str, float]:
    ranked_sents = [(doc.sentences[s].pid, doc.sentences[s].idx) for s in res.ranked_sids]
    m = metrics.retrieval_metrics(ranked_sents, ex.sp_sents, res.para_ranking, ex.sp_pids)
    if ex.sp_sents:
        pred = {(doc.sentences[s].pid, doc.sentences[s].idx) for s in res.sp_sids}
        m.update(metrics.sp_metrics(pred, ex.sp_sents))
    m["chain_both"] = float(ex.sp_pids <= set(res.chain)) if ex.sp_pids else float("nan")
    return m


def run(examples, configs: Dict[str, RetrieverConfig], verbose=True, checkpoint=None):
    full = GraphFusionRetriever(RetrieverConfig())
    rets = {name: GraphFusionRetriever(cfg) for name, cfg in configs.items()}
    rows: Dict[str, List[Dict]] = {n: [] for n in configs}
    t0 = time.time()
    for i, ex in enumerate(examples):
        doc = datasets.to_document(ex)
        idx = full.index(doc)
        for name, r in rets.items():
            res = r.retrieve(r.refuse(idx), ex.question)
            m = score_example(ex, doc, res)
            m["qtype"] = ex.qtype
            rows[name].append(m)
        if verbose and (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(examples)}  {time.time() - t0:.0f}s", flush=True)
            if checkpoint:
                json.dump({"done": i + 1, "rows": rows}, open(checkpoint, "w"))
    return rows


def summarise(rows: Dict[str, List[Dict]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for name, rs in rows.items():
        keys = [k for k in rs[0] if k != "qtype"]
        out[name] = {k: round(metrics.mean(r[k] for r in rs), 4) for k in keys}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa", choices=list(datasets.PATHS))
    ap.add_argument("--part", default="tune", choices=["tune", "eval"])
    ap.add_argument("--num", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--configs", default=",".join(ABLATIONS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    exs = datasets.split(datasets.load(args.dataset), args.num, args.seed, args.part)
    base = RetrieverConfig()
    configs = {n: replace(base, **ABLATIONS[n]) for n in args.configs.split(",")}
    rows = run(exs, configs, checkpoint=(args.out + ".partial") if args.out else None)
    summ = summarise(rows)
    keys = ["para_both@2", "para_both@3", "chain_both", "sp_recall@5", "sp_recall@10",
            "sp_f1", "sp_em", "para_mrr"]
    print(f"\n{'config':<20}" + "".join(f"{k:>14}" for k in keys))
    for n, m in summ.items():
        print(f"{n:<20}" + "".join(f"{m.get(k, float('nan')):>14.4f}" for k in keys))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"args": vars(args), "summary": summ, "rows": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
