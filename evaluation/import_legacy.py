"""Score the original (v1) system with the same metric code as GraphFusion.

The v1 pipeline is kept unchanged in baselines/legacy_v1/. Run it on the same
dev questions (the split permutation is identical), then convert:

    cd baselines/legacy_v1 && python hotpot_dataset.py \
        --dataset ../../data/hotpot_dev_distractor_v1.json --level hard --num 100
    python -m evaluation.import_legacy --legacy data/hotpot_all_qa_output.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import datasets, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", default=os.path.join(datasets.DATA_DIR, "hotpot_all_qa_output.json"))
    ap.add_argument("--out", default=os.path.join(datasets.ROOT, "results", "hotpotqa", "legacy_v1.jsonl"))
    args = ap.parse_args()
    data = {e.id: e for e in datasets.load("hotpotqa")}
    legacy = json.load(open(args.legacy))["qa"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in legacy:
            ex = data[r["_id"]]
            pred = r["predicted_answer"]
            if pred == "No answer found":
                pred = ""
            m = metrics.answer_metrics(pred, ex.answers)
            # v1 is extractive over the whole document, so ground against it.
            full = " ".join(" ".join(s) for _, s in ex.paragraphs)
            m["grounded"] = metrics.grounded(pred, full, bool(r.get("evidence_spans")))
            m["hallucination"] = float(m["acc"] == 0 and m["grounded"] == 0)
            rec = {"id": ex.id, "qtype": ex.qtype, "question": ex.question, "gold": ex.answers,
                   "pred": pred, "metrics": m, "time_s": r.get("time_s"),
                   "confidence": r.get("confidence"),
                   "sentences": {str(i): s for i, s in enumerate(r.get("evidence_spans", []))},
                   "context_sids": list(range(len(r.get("evidence_spans", []))))}
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(legacy)} legacy records -> {args.out}")


if __name__ == "__main__":
    main()
