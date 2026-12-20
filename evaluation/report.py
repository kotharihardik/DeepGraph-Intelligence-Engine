"""Aggregate per-question results into tables with CIs and significance tests.

    python -m evaluation.report --dataset hotpotqa
writes results/<dataset>/summary.json and results/<dataset>/summary.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import metrics as M  # noqa: E402
from evaluation.datasets import ROOT  # noqa: E402

ORDER = ["legacy_v1", "closed_book", "full_context", "bm25_rag", "dense_rag",
         "gf_no_graph", "gf_no_chain", "gf_no_kg", "gf_no_span", "gf_no_drg", "graphfusion"]
LABEL = {
    "legacy_v1": "Original system (v1)",
    "closed_book": "LLM closed-book",
    "full_context": "LLM + all paragraphs",
    "bm25_rag": "BM25 RAG",
    "dense_rag": "Dense+rerank RAG",
    "gf_no_graph": "GraphFusion w/o graphs",
    "gf_no_chain": "GraphFusion w/o multi-hop chain",
    "gf_no_kg": "GraphFusion w/o KG",
    "gf_no_span": "GraphFusion w/o Span Graph",
    "gf_no_drg": "GraphFusion w/o DRG",
    "graphfusion": "**GraphFusion (ours)**",
}
MAIN = ["em", "f1", "acc", "llm_judge", "sas", "sp_f1", "sp_para_f1", "joint_f1", "para_both@2",
        "grounded", "hallucination", "nli_faithful", "citation_precision"]
SIG = ["em", "f1", "acc", "llm_judge", "sp_f1", "joint_f1", "hallucination"]


def load_dir(d: str) -> Dict[str, List[Dict]]:
    out = {}
    for p in glob.glob(os.path.join(d, "*.jsonl")):
        name = os.path.basename(p)[:-6]
        with open(p) as f:
            out[name] = [json.loads(l) for l in f if l.strip()]
    return out


def error_taxonomy(rows: List[Dict]) -> Dict[str, float]:
    """Where do wrong answers come from?"""
    c = Counter()
    for r in rows:
        m = r["metrics"]
        if m.get("acc", 0) == 1 or m.get("llm_judge", 0) == 1:
            c["correct"] += 1
        elif "para_both@3" in m and m["para_both@3"] < 1:
            c["retrieval_miss"] += 1
        elif m.get("grounded", 1) == 0:
            c["hallucinated (answer not in context)"] += 1
        else:
            c["reasoning/reading error (grounded but wrong)"] += 1
    n = max(1, len(rows))
    return {k: round(v / n, 4) for k, v in c.items()}


def summarise(systems: Dict[str, List[Dict]]) -> Dict:
    ids = None
    for rows in systems.values():
        s = {r["id"] for r in rows}
        ids = s if ids is None else ids & s
    ids = sorted(ids or [])
    by_id = {n: {r["id"]: r for r in rows} for n, rows in systems.items()}
    out = {"n_questions": len(ids), "systems": {}, "significance": {}, "by_type": {}}
    for name, d in by_id.items():
        rows = [d[i] for i in ids]
        keys = sorted({k for r in rows for k in r["metrics"]})
        agg = {}
        for k in keys:
            vals = [r["metrics"].get(k, np.nan) for r in rows]
            mu, lo, hi = M.bootstrap_ci(vals)
            agg[k] = {"mean": mu, "lo": lo, "hi": hi,
                      "n": int(np.sum(~np.isnan(np.asarray(vals, float))))}
        conf = [r.get("confidence") for r in rows]
        if all(c is not None for c in conf):
            corr = [r["metrics"].get("acc", 0) for r in rows]
            agg["auroc"] = {"mean": M.auroc(conf, corr)}
            agg["ece"] = {"mean": M.ece(conf, corr)}
        lat = [r.get("time_s") for r in rows if r.get("time_s") is not None]
        agg["latency_s"] = {"mean": float(np.mean(lat)) if lat else float("nan"),
                            "p50": float(np.median(lat)) if lat else float("nan")}
        out["systems"][name] = agg
        out.setdefault("errors", {})[name] = error_taxonomy(rows)
        types = defaultdict(list)
        for r in rows:
            types[r["qtype"]].append(r)
        out["by_type"][name] = {t: {k: M.mean(r["metrics"].get(k, np.nan) for r in rs)
                                    for k in ("em", "f1", "acc", "sp_f1", "joint_f1")}
                                | {"n": len(rs)} for t, rs in types.items()}
    ref = "graphfusion"
    if ref in by_id:
        for name in by_id:
            if name == ref:
                continue
            out["significance"][name] = {}
            for k in SIG:
                a = [by_id[ref][i]["metrics"].get(k, np.nan) for i in ids]
                b = [by_id[name][i]["metrics"].get(k, np.nan) for i in ids]
                mask = ~(np.isnan(a) | np.isnan(b))
                if mask.sum() >= 10:
                    out["significance"][name][k] = M.paired_bootstrap(np.asarray(a)[mask],
                                                                      np.asarray(b)[mask])
    return out


def fmt(x, ci=False, pct=True):
    if x is None:
        return "–"
    mu = x.get("mean")
    if mu is None or (isinstance(mu, float) and np.isnan(mu)):
        return "–"
    s = f"{100 * mu:.1f}" if pct else f"{mu:.2f}"
    if ci and "lo" in x and not np.isnan(x["lo"]):
        s += f" ±{100 * (x['hi'] - x['lo']) / 2:.1f}"
    return s


def to_markdown(summ: Dict, dataset: str) -> str:
    names = [n for n in ORDER if n in summ["systems"]] + \
            [n for n in summ["systems"] if n not in ORDER]
    has = {k for n in names for k in summ["systems"][n]}
    cols = [k for k in MAIN if k in has]
    head = {"em": "EM", "f1": "F1", "acc": "Acc", "llm_judge": "LLM-judge", "sas": "SAS",
            "sp_f1": "SP-F1", "sp_para_f1": "SP-para-F1", "joint_f1": "Joint-F1", "para_both@2": "Both-gold@2",
            "grounded": "Grounded", "hallucination": "Halluc.↓", "nli_faithful": "NLI-faithful",
            "citation_precision": "Cite-prec"}
    L = [f"## {dataset} — {summ['n_questions']} questions (same questions for every system)\n",
         "| System | " + " | ".join(head[c] for c in cols) + " | s/q |",
         "|---|" + "---|" * (len(cols) + 1)]
    for n in names:
        s = summ["systems"][n]
        cells = [fmt(s.get(c), ci=c in ("em", "f1", "acc")) for c in cols]
        L.append(f"| {LABEL.get(n, n)} | " + " | ".join(cells) +
                 f" | {s['latency_s']['mean']:.1f} |")
    L.append("\nAll numbers are percentages; `±` is the half-width of the 95% bootstrap CI.\n")
    if summ["significance"]:
        L.append("### Paired bootstrap: GraphFusion minus system (Δ points, p-value)\n")
        ks = SIG
        L.append("| System | " + " | ".join(ks) + " |")
        L.append("|---|" + "---|" * len(ks))
        for n in names:
            if n not in summ["significance"]:
                continue
            row = []
            for k in ks:
                v = summ["significance"][n].get(k)
                row.append("–" if not v else f"{100 * v['diff']:+.1f} (p={v['p_value']:.3f})")
            L.append(f"| {LABEL.get(n, n)} | " + " | ".join(row) + " |")
    L.append("\n### By question type (EM / F1 / SP-F1)\n")
    types = sorted({t for n in names for t in summ["by_type"][n]})
    L.append("| System | " + " | ".join(types) + " |")
    L.append("|---|" + "---|" * len(types))
    for n in names:
        bt = summ["by_type"][n]
        cells = []
        for t in types:
            v = bt.get(t)
            if not v:
                cells.append("–")
                continue
            sp = "" if np.isnan(v["sp_f1"]) else f" / {100 * v['sp_f1']:.1f}"
            cells.append(f"{100 * v['em']:.1f} / {100 * v['f1']:.1f}{sp} (n={v['n']})")
        L.append(f"| {LABEL.get(n, n)} | " + " | ".join(cells) + " |")
    L.append("\n### Error taxonomy (share of all questions)\n")
    for n in names:
        L.append(f"- {LABEL.get(n, n)}: " + ", ".join(f"{k} {100 * v:.1f}%"
                                                     for k, v in summ["errors"][n].items()))
    gf = summ["systems"].get("graphfusion", {})
    if "auroc" in gf:
        L.append(f"\nGraphFusion confidence calibration: AUROC {gf['auroc']['mean']:.3f}, "
                 f"ECE {gf['ece']['mean']:.3f}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--systems", default=None, help="comma list to include (default: all)")
    args = ap.parse_args()
    d = args.dir or os.path.join(ROOT, "results", args.dataset)
    systems = load_dir(d)
    if args.systems:
        systems = {k: v for k, v in systems.items() if k in args.systems.split(",")}
    summ = summarise(systems)
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    md = to_markdown(summ, args.dataset)
    with open(os.path.join(d, "summary.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
