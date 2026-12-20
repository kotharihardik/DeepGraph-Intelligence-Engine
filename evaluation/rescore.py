"""Recompute deterministic metrics from saved raw outputs (no model calls).

Generation and scoring are decoupled: a metric fix is applied to every system
by re-scoring, never by re-running the LLM. Judge metrics (sas, nli_*,
llm_judge) are preserved.

    python -m evaluation.rescore --dataset hotpotqa
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import datasets  # noqa: E402
from evaluation.run_eval import score  # noqa: E402

JUDGE_KEYS = ("sas", "nli_entail", "nli_faithful", "llm_judge")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--dir", default=None)
    args = ap.parse_args()
    d = args.dir or os.path.join(datasets.ROOT, "results", args.dataset)
    data = {e.id: e for e in datasets.load(args.dataset)}
    docs = {}
    for path in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        name = os.path.basename(path)
        if name.endswith(".retrieval.jsonl") or name.startswith("legacy_v1"):
            continue
        rows = [json.loads(l) for l in open(path) if l.strip()]
        for r in rows:
            ex = data[r["id"]]
            if name.startswith("closed_book"):
                new = score(ex, None, r.get("pred") or "", [], [], "", [], [])
            else:
                if ex.id not in docs:
                    docs[ex.id] = datasets.to_document(ex)
                doc = docs[ex.id]
                ctx_sids = r.get("context_sids", [])
                context = "\n".join(doc.sentences[s].text for s in ctx_sids)
                ranking = r.get("para_ranking") or ([] if name.startswith("full_context")
                                                    else r.get("context_pids", []))
                new = score(ex, doc, r.get("pred") or "", r.get("cited", []), r.get("sp", []),
                            context, ranking, r.get("ranked_sids", []))
                if "para_both@2" in r["metrics"] and "para_both@2" not in new:
                    for k in r["metrics"]:
                        if k.startswith(("para_", "sp_recall@")):
                            new[k] = r["metrics"][k]
            for k in JUDGE_KEYS:
                if k in r["metrics"]:
                    new[k] = r["metrics"][k]
            r["metrics"] = new
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, path)
        print(f"rescored {len(rows):4d}  {name}")


if __name__ == "__main__":
    main()
