"""Metric sanity tests:  python -m pytest -q tests"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import metrics as M  # noqa: E402
from parser.reader import choice_options, is_yes_no, postprocess  # noqa: E402
from parser.text_utils import BM25, rrf  # noqa: E402


def test_official_normalisation_and_em():
    assert M.em("The United States.", "united states") == 1.0
    assert M.em("US", "United States") == 0.0


def test_f1_yes_no_is_all_or_nothing():
    # Official HotpotQA: yes/no answers get no partial credit.
    assert M.f1("yes it is", "yes") == 0.0
    assert M.f1("yes", "yes") == 1.0


def test_f1_partial():
    f, p, r = M.f1_prf("Denver Colorado", "Denver")
    assert abs(p - 0.5) < 1e-9 and r == 1.0 and abs(f - 2 / 3) < 1e-9


def test_no_credit_for_empty_prediction():
    # v1's substring_match returned 1.0 for "" because "" in "gold" is True.
    assert M.cover_em("", "Paris") == 0.0
    assert M.f1("", "Paris") == 0.0
    assert M.grounded("", "Paris is in France", True) == 0.0


def test_cover_em_word_boundary():
    assert M.cover_em("born in Paris, France", "Paris") == 1.0
    assert M.cover_em("Parisian", "Paris") == 0.0


def test_sp_and_joint():
    gold = {(0, 0), (1, 2)}
    sp = M.sp_metrics({(0, 0), (1, 1)}, gold)
    assert sp["sp_prec"] == 0.5 and sp["sp_recall"] == 0.5 and sp["sp_em"] == 0.0
    ans = M.answer_metrics("Paris", ["Paris"])
    j = M.joint_metrics(ans, 1.0, 1.0, sp)
    assert abs(j["joint_f1"] - 0.5) < 1e-9 and j["joint_em"] == 0.0


def test_retrieval_metrics():
    m = M.retrieval_metrics([(0, 0), (2, 1), (1, 2)], {(0, 0), (1, 2)}, [0, 2, 1], {0, 1})
    assert m["sp_recall@2"] == 0.5 and m["para_both@2"] == 0.0 and m["para_both@3"] == 1.0
    assert m["para_mrr"] == 1.0


def test_auroc_and_bootstrap():
    assert M.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    mu, lo, hi = M.bootstrap_ci([1, 0] * 100)
    assert lo < mu < hi and abs(mu - 0.5) < 1e-9
    t = M.paired_bootstrap(np.ones(50), np.zeros(50))
    assert t["diff"] == 1.0 and t["p_value"] < 0.01


def test_reader_postprocess():
    assert is_yes_no("Were Scott Derrickson and Ed Wood of the same nationality?")
    assert not is_yes_no("Is the Eiffel Tower or Big Ben older?")
    assert choice_options("Which came first, Alpha or the Beta?") == ["Alpha", "Beta"]
    assert postprocess("Are both American?", "Yes, both are.", "")[0] == "yes"
    ans, steps = postprocess("Who is older, Ann Lee or Bob Ray?", "Bob Ray is older", "")
    assert ans == "Bob Ray" and "option_snap" in steps


def test_bm25_and_rrf():
    bm = BM25(["the cat sat", "dogs bark loudly", "a cat and a dog"])
    s = bm.scores("cat")
    assert s[0] > 0 and s[2] > 0 and s[1] == 0
    fused = rrf([[1, 2, 3], [3, 1, 2]])
    assert max(fused, key=fused.get) == 1


def test_short_alias_does_not_inflate_cover_em():
    golds = ["India", "IN", "Republic of India"]
    assert M.answer_metrics("born in Paris", golds)["acc"] == 0.0
    assert M.answer_metrics("IN", golds)["acc"] == 1.0
    assert M.answer_metrics("the Republic of India", golds)["acc"] == 1.0


def test_postprocess_strips_quotes():
    assert postprocess("Which novel?", '"Slaughterhouse-Five', "")[0] == "Slaughterhouse-Five"
