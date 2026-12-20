"""Post-hoc semantic and faithfulness judges (same judges for every system).

  sas           Semantic Answer Similarity (Risch et al., 2021): cross-encoder
                STS score between prediction and gold, max over aliases, [0, 1]
  nli_entail    P(entailment) that the evidence the system cited (or, if it
                cited nothing, its whole context) entails the claim
                "The answer to <question> is <prediction>." (NLI DeBERTa-v3)
  nli_faithful  nli_entail >= 0.5
  llm_judge     1 if an LLM judge says the prediction matches the gold answer.
                The judge sees only question / gold / prediction, never the
                system's context, so it measures correctness, not style.

Run after run_eval (models are loaded one at a time to stay within 8 GB):
    python -m evaluation.judge --dataset hotpotqa [--skip-llm]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.datasets import ROOT  # noqa: E402
from parser import config  # noqa: E402
from parser.model_cache import get_cross_encoder  # noqa: E402

JUDGE_PROMPT = (
    "You are grading a question-answering system. Decide whether the predicted answer "
    "means the same thing as the gold answer for this question (ignore formatting, "
    "articles, abbreviations and extra detail that does not change the meaning). "
    'Reply with JSON {{"correct": true}} or {{"correct": false}}.\n\n'
    "Question: {q}\nGold answer: {gold}\nPredicted answer: {pred}"
)


def _load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _save(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def premise_of(r) -> str:
    sents = r.get("sentences", {})
    ids = r.get("cited") or r.get("context_sids") or []
    return " ".join(sents[str(i)] for i in ids if str(i) in sents)


def run_sas(files):
    ce = get_cross_encoder(config.SAS_MODEL)
    for path in files:
        rows = _load(path)
        todo = [r for r in rows if "sas" not in r["metrics"]]
        if not todo:
            continue
        pairs, owners = [], []
        for i, r in enumerate(todo):
            for g in r["gold"]:
                pairs.append((r.get("pred") or "", g))
                owners.append(i)
        scores = ce.predict(pairs, batch_size=32, show_progress_bar=False)
        best = {}
        for o, s in zip(owners, np.atleast_1d(scores)):
            best[o] = max(best.get(o, 0.0), float(s))
        for i, r in enumerate(todo):
            r["metrics"]["sas"] = float(np.clip(best[i], 0, 1))
        _save(path, rows)
        print(f"  sas  -> {os.path.basename(path)} ({len(todo)})")


def run_nli(files):
    ce = get_cross_encoder(config.NLI_MODEL)
    for path in files:
        if os.path.basename(path).startswith("closed_book"):
            continue
        rows = _load(path)
        todo = [r for r in rows if "nli_entail" not in r["metrics"] and premise_of(r)]
        if not todo:
            continue
        pairs = [(premise_of(r)[:2000],
                  f'The answer to the question "{r["question"]}" is {r.get("pred") or "unknown"}.')
                 for r in todo]
        logits = ce.predict(pairs, batch_size=8, show_progress_bar=False)
        logits = np.atleast_2d(logits)
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs = probs / probs.sum(1, keepdims=True)
        for r, p in zip(todo, probs):
            r["metrics"]["nli_entail"] = float(p[1])
            r["metrics"]["nli_faithful"] = float(p[1] >= 0.5)
        _save(path, rows)
        print(f"  nli  -> {os.path.basename(path)} ({len(todo)})")


def run_llm_judge(files):
    from parser.reader import LLMReader
    reader = LLMReader()
    if not reader.available():
        print("  [llm_judge] Ollama not reachable - skipped")
        return
    for path in files:
        rows = _load(path)
        todo = [r for r in rows if "llm_judge" not in r["metrics"]]
        for k, r in enumerate(todo):
            pred = (r.get("pred") or "").strip()
            if not pred:
                r["metrics"]["llm_judge"] = 0.0
                continue
            if r["metrics"].get("em", 0) == 1.0:
                r["metrics"]["llm_judge"] = 1.0     # exact matches need no judge
                continue
            msg = [{"role": "user", "content": JUDGE_PROMPT.format(
                q=r["question"], gold=" / ".join(r["gold"]), pred=pred)}]
            try:
                out = json.loads(reader.chat(msg, max_tokens=20))
                r["metrics"]["llm_judge"] = float(bool(out.get("correct")))
            except Exception:
                r["metrics"]["llm_judge"] = float("nan")
            if (k + 1) % 50 == 0:
                _save(path, rows)
        if todo:
            _save(path, rows)
            print(f"  llm_judge -> {os.path.basename(path)} ({len(todo)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()
    d = args.dir or os.path.join(ROOT, "results", args.dataset)
    files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
    print(f"Judging {len(files)} files in {d}")
    run_sas(files)
    run_nli(files)
    if not args.skip_llm:
        run_llm_judge(files)


if __name__ == "__main__":
    main()
