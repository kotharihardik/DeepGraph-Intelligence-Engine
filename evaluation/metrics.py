"""Evaluation metrics.

Answer quality (lexical)
  em, f1                 official HotpotQA / SQuAD normalisation (Yang et al., 2018)
  acc (cover-EM)         gold answer contained in the prediction; standard in
                         LLM-reader papers (e.g. IRCoT, Self-RAG) because LLMs
                         answer correctly but verbosely
Answer quality (semantic) - computed post hoc in evaluation/judge.py
  sas                    Semantic Answer Similarity, cross-encoder STS
                         (Risch et al., 2021)
  llm_judge              LLM-as-a-judge correctness against the gold answer
Evidence / explainability (HotpotQA official)
  sp_em, sp_f1           supporting-fact EM/F1 over (title, sentence) pairs
  joint_em, joint_f1     answer AND supporting facts both right
Retrieval
  sp_recall@k            fraction of gold supporting sentences in top-k
  para_both@k            both (all) gold paragraphs in top-k paragraphs
  para_recall@k          fraction of gold paragraphs in top-k
Faithfulness / hallucination
  grounded               answer string appears in the context given to the
                         reader (yes/no answers count as grounded only if the
                         reader cited evidence)
  hallucination          wrong AND not grounded: the answer was not taken from
                         the evidence at all
  nli_faithful           cited evidence entails the answer statement (NLI
                         cross-encoder, computed post hoc in judge.py)
  citation_precision     cited sentences that are gold supporting facts
Calibration
  auroc, ece             does the system's confidence separate right from wrong
Statistics
  bootstrap_ci           95% percentile bootstrap CI of a mean
  paired_bootstrap       two-sided p-value for the difference of two systems
                         on the same questions
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np


# ------------------------------------------------------------------- answers
def normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_prf(pred: str, gold: str) -> Tuple[float, float, float]:
    """Official HotpotQA F1 (yes/no/noanswer must match exactly)."""
    np_, ng = normalize_answer(pred), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (np_ in special or ng in special) and np_ != ng:
        return 0.0, 0.0, 0.0
    pt, gt = np_.split(), ng.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0, 0.0, 0.0
    p, r = same / len(pt), same / len(gt)
    return 2 * p * r / (p + r), p, r


def f1(pred: str, gold: str) -> float:
    return f1_prf(pred, gold)[0]


def cover_em(pred: str, gold: str) -> float:
    np_, ng = normalize_answer(pred), normalize_answer(gold)
    if not ng:
        return 0.0
    return float(re.search(rf"(^| ){re.escape(ng)}( |$)", np_) is not None)


def best_over(fn, pred: str, golds: Sequence[str]) -> float:
    return max(fn(pred, g) for g in golds) if golds else 0.0


def answer_metrics(pred: str, golds: Sequence[str]) -> Dict[str, float]:
    # Cover-EM ignores very short aliases (MuSiQue lists "IN" for India), which
    # would otherwise match any prediction containing the word "in"; for those
    # aliases only an exact match counts.
    long_golds = [g for g in golds if len(normalize_answer(g)) >= 3]
    acc = max(best_over(cover_em, pred, long_golds), best_over(em, pred, golds))
    return {"em": best_over(em, pred, golds),
            "f1": best_over(f1, pred, golds),
            "acc": acc}


# ---------------------------------------------------------- supporting facts
def sp_metrics(pred: Set[Tuple[int, int]], gold: Set[Tuple[int, int]]) -> Dict[str, float]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"sp_em": float(pred == gold), "sp_f1": f, "sp_prec": p, "sp_recall": r}


def joint_metrics(ans: Dict[str, float], ans_p: float, ans_r: float,
                  sp: Dict[str, float]) -> Dict[str, float]:
    jp, jr = ans_p * sp["sp_prec"], ans_r * sp["sp_recall"]
    jf = 2 * jp * jr / (jp + jr) if jp + jr else 0.0
    return {"joint_em": ans["em"] * sp["sp_em"], "joint_f1": jf}


# ----------------------------------------------------------------- retrieval
def retrieval_metrics(ranked_sents: Sequence[Tuple[int, int]], gold_sents: Set[Tuple[int, int]],
                      ranked_pids: Sequence[int], gold_pids: Set[int],
                      ks_sent=(2, 5, 10), ks_para=(2, 3, 5)) -> Dict[str, float]:
    out = {}
    if gold_sents:
        for k in ks_sent:
            out[f"sp_recall@{k}"] = len(set(ranked_sents[:k]) & gold_sents) / len(gold_sents)
    if gold_pids:
        for k in ks_para:
            top = set(ranked_pids[:k])
            out[f"para_recall@{k}"] = len(top & gold_pids) / len(gold_pids)
            out[f"para_both@{k}"] = float(gold_pids <= top)
        rr = 0.0
        for i, p in enumerate(ranked_pids):
            if p in gold_pids:
                rr = 1.0 / (i + 1)
                break
        out["para_mrr"] = rr
    return out


# --------------------------------------------------------- groundedness
def grounded(pred: str, context: str, cited_any: bool) -> float:
    n = normalize_answer(pred)
    if not n:
        return 0.0
    if n in ("yes", "no"):
        return float(cited_any)
    return float(f" {n} " in f" {normalize_answer(context)} ")


# --------------------------------------------------------------- calibration
def auroc(conf: Sequence[float], correct: Sequence[float]) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float) > 0.5
    pos, neg = conf[correct], conf[~correct]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U statistic with ties counted as 1/2.
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def ece(conf: Sequence[float], correct: Sequence[float], bins: int = 10) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


# ---------------------------------------------------------------- statistics
def bootstrap_ci(values: Iterable[float], n_boot: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> Tuple[float, float, float]:
    v = np.asarray(list(values), float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000,
                     seed: int = 0) -> Dict[str, float]:
    """Two-sided paired bootstrap test of mean(a) - mean(b) (Efron & Tibshirani)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_value": float(min(1.0, p))}


def mean(values: Iterable[float]) -> float:
    v = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else float("nan")
