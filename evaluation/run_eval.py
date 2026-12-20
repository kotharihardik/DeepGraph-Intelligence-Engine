"""End-to-end QA evaluation of GraphFusion, ablations and baselines.

Every context-based system uses the same LLM, prompt and post-processing; only
the context selection differs, so score differences are attributable to
retrieval. Per-question records are appended to
results/<dataset>/<system>.jsonl (re-running resumes where it stopped).

    python -m evaluation.run_eval --dataset hotpotqa --num 200 \
        --systems graphfusion,dense_rag,bm25_rag,full_context,closed_book
    python -m evaluation.report --dataset hotpotqa
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import datasets, metrics  # noqa: E402
from evaluation.retrieval_eval import ABLATIONS  # noqa: E402
from parser.pipeline import (GraphFusionQA, light_index, retrieval_from_json,  # noqa: E402
                             retrieval_to_json)
from parser.reader import LLMReader, SYSTEM, postprocess, build_context  # noqa: E402
from parser.retriever import GraphFusionRetriever, RetrieverConfig  # noqa: E402
from parser.text_utils import BM25  # noqa: E402

RESULTS = os.path.join(datasets.ROOT, "results")

# GraphFusion variants map onto retriever ablations; the rest are baselines.
GRAPH_SYSTEMS = {
    "graphfusion": "graphfusion",
    "gf_no_kg": "no_kg",
    "gf_no_span": "no_span",
    "gf_no_drg": "no_drg",
    "gf_no_graph": "no_graph",
    "gf_no_chain": "no_chain",
    "dense_rag": "no_graph_no_chain",   # BGE + BM25 hybrid + cross-encoder, top-k paragraphs
}
BASELINES = ("bm25_rag", "full_context", "closed_book")


def _closed_book(reader: LLMReader, question: str):
    msgs = [{"role": "system", "content": "Answer the question from your own knowledge. "
             'Reply with JSON {"answer": "<shortest possible answer>"}; use exactly "yes" or '
             '"no" for yes/no questions.'},
            {"role": "user", "content": f"Question: {question}"}]
    t0 = time.perf_counter()
    try:
        raw = json.loads(reader.chat(msgs)).get("answer", "")
        err = None
    except Exception as exc:
        raw, err = "", str(exc)
    ans, steps = postprocess(question, str(raw), "")
    return ans, str(raw), time.perf_counter() - t0, err


def score(ex, doc, pred: str, cited: List[int], sp_sids: List[int], context: str,
          para_ranking: List[int], ranked_sids: List[int]) -> Dict:
    m = metrics.answer_metrics(pred, ex.answers)
    _, ap, ar = max((metrics.f1_prf(pred, g) for g in ex.answers), key=lambda x: x[0])
    m["grounded"] = metrics.grounded(pred, context, bool(cited)) if context else float("nan")
    m["hallucination"] = (float(m["acc"] == 0 and m["grounded"] == 0)
                          if context else float("nan"))
    if ex.sp_sents and doc is not None:
        pred_sp = {(doc.sentences[s].pid, doc.sentences[s].idx) for s in sp_sids}
        sp = metrics.sp_metrics(pred_sp, ex.sp_sents)
        m.update(sp)
        m.update(metrics.joint_metrics(m, ap, ar, sp))
    if ex.sp_pids and doc is not None:
        pp = {doc.sentences[s].pid for s in sp_sids}
        tp = len(pp & ex.sp_pids)
        pr, rc = (tp / len(pp) if pp else 0.0), tp / len(ex.sp_pids)
        m["sp_para_f1"] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    if cited and doc is not None:
        if ex.sp_sents:
            m["citation_precision"] = float(np.mean(
                [(doc.sentences[s].pid, doc.sentences[s].idx) in ex.sp_sents for s in cited]))
        m["citation_para_precision"] = float(np.mean([doc.sentences[s].pid in ex.sp_pids for s in cited]))
    if para_ranking and ex.sp_pids:
        ranked_sents = [(doc.sentences[s].pid, doc.sentences[s].idx) for s in ranked_sids]
        m.update(metrics.retrieval_metrics(ranked_sents, ex.sp_sents, para_ranking, ex.sp_pids))
    return m


def retrieve_phase(qa: GraphFusionQA, todo, cache_path: str) -> Dict[str, Dict]:
    """Phase 1: retrieval for every question (encoders on the GPU, no LLM)."""
    cache: Dict[str, Dict] = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            for l in f:
                if l.strip():
                    d = json.loads(l)
                    cache[d["id"]] = d
    need = [e for e in todo if e.id not in cache]
    print(f"  retrieval phase: {len(cache)} cached, {len(need)} to run", flush=True)
    if need:
        LLMReader().unload()   # the LLM and the encoders never share the GPU
    t_start = time.time()
    with open(cache_path, "a") as f:
        for i, ex in enumerate(need):
            doc = datasets.to_document(ex)
            idx = qa.index(doc)
            t0 = time.perf_counter()
            ret = qa.retriever.retrieve(idx, ex.question)
            d = {"id": ex.id, "ret": retrieval_to_json(ret),
                 "t_retrieve": time.perf_counter() - t0,
                 "index_timings": {f"index_{k}": v for k, v in idx.timings.items()}}
            f.write(json.dumps(d) + "\n")
            f.flush()
            cache[ex.id] = d
            if (i + 1) % 25 == 0:
                print(f"    retrieved {i + 1}/{len(need)}  {(time.time() - t_start) / (i + 1):.1f}s/q",
                      flush=True)
    return cache


def run_system(system: str, examples, out_path: str, context_paras: int, graph_qa_cache: Dict):
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        ok = [r for r in rows if not r.get("error")]
        if len(ok) != len(rows):   # re-run questions whose LLM call failed
            print(f"  re-running {len(rows) - len(ok)} records that ended in an error")
            with open(out_path, "w") as f:
                for r in ok:
                    f.write(json.dumps(r) + "\n")
        done = {r["id"] for r in ok}
    todo = [e for e in examples if e.id not in done]
    print(f"[{system}] {len(done)} done, {len(todo)} to run -> {out_path}", flush=True)
    if not todo:
        return
    reader = LLMReader()
    if not reader.available():
        raise SystemExit("Ollama / model not reachable; start `ollama serve` first.")
    qa = None
    if system in GRAPH_SYSTEMS:
        key = (system, context_paras)
        if key not in graph_qa_cache:
            cfg = replace(RetrieverConfig(), **ABLATIONS[GRAPH_SYSTEMS[system]])
            graph_qa_cache[key] = GraphFusionQA(cfg, reader="llm", context_paras=context_paras)
        qa = graph_qa_cache[key]

    retrieved = {}
    if qa is not None:
        retrieved = retrieve_phase(qa, todo, out_path.replace(".jsonl", ".retrieval.jsonl"))
        qa.release_encoders()

    t_start = time.time()
    with open(out_path, "a") as f:
        for i, ex in enumerate(todo):
            t0 = time.perf_counter()
            rec = {"id": ex.id, "qtype": ex.qtype, "question": ex.question, "gold": ex.answers}
            doc = None
            if system == "closed_book":
                pred, raw, lat, err = _closed_book(reader, ex.question)
                rec.update(pred=pred, raw=raw, error=err, latency_s=lat)
                rec["metrics"] = score(ex, None, pred, [], [], "", [], [])
            else:
                doc = datasets.to_document(ex)
                if qa is not None:
                    idx = light_index(doc)
                    cached = retrieved[ex.id]
                    res = qa.read(idx, retrieval_from_json(cached["ret"]), ex.question,
                                  t_ret=cached["t_retrieve"])
                    res["timings"].update(cached["index_timings"])
                    rec.update(pred=res["answer"], raw=res["raw_answer"], reasoning=res["reasoning"],
                               cited=res["cited_sids"], sp=res["sp_sids"], chain=res["chain"],
                               retriever_sp=res["retriever_sp_sids"],
                               context_pids=res["context_pids"], confidence=res["confidence"],
                               bridge=res["bridge_entities"], q_entities=res["question_entities"],
                               paths=res["graph_paths"], postprocess=res["postprocess"],
                               error=res["error"], timings=res["timings"])
                    rec["metrics"] = score(ex, doc, res["answer"], res["cited_sids"], res["sp_sids"],
                                           res["context"], res["para_ranking"], res["ranked_sids"])
                    rec["context_sids"] = [s for p in res["context_pids"] for s in doc.paragraphs[p].sids]
                else:
                    if system == "full_context":
                        pids = list(range(len(doc.paragraphs)))
                        ranking = []
                    else:  # bm25_rag: paragraph-level BM25, top-k paragraphs
                        bm = BM25([f"{p.title} {doc.paragraph_text(p.pid)}" for p in doc.paragraphs])
                        ranking = [int(p) for p in np.argsort(-bm.scores(ex.question))]
                        pids = ranking[:context_paras]
                    # Candidates for span snapping are not available without the span graph.
                    out = reader.read(doc, pids, ex.question)
                    rec.update(pred=out.answer, raw=out.raw_answer, reasoning=out.reasoning,
                               cited=out.cited_sids, sp=out.cited_sids, context_pids=pids,
                               postprocess=out.postprocess, error=out.error,
                               timings={"read": out.latency_s})
                    rec["metrics"] = score(ex, doc, out.answer, out.cited_sids, out.cited_sids,
                                           out.context, ranking, [])
                    rec["context_sids"] = [s for p in pids for s in doc.paragraphs[p].sids]
                rec["sentences"] = {str(s): doc.sentences[s].text
                                    for s in set(rec.get("context_sids", [])) | set(rec.get("cited", []))}
            rec["time_s"] = round(time.perf_counter() - t0, 3)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 10 == 0 or i == len(todo) - 1:
                el = time.time() - t_start
                print(f"  [{system}] {i + 1}/{len(todo)}  {el / (i + 1):.1f}s/q", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa", choices=list(datasets.PATHS))
    ap.add_argument("--num", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--part", default="eval", choices=["eval", "tune"])
    ap.add_argument("--systems", default="graphfusion,dense_rag,bm25_rag,full_context,closed_book")
    ap.add_argument("--context-paras", type=int, default=None,
                    help="paragraphs given to the reader (default: 3 HotpotQA, 5 MuSiQue)")
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    args = ap.parse_args()
    k = args.context_paras or (3 if args.dataset == "hotpotqa" else 5)
    exs = datasets.split(datasets.load(args.dataset), args.num, args.seed, args.part)
    out_dir = os.path.join(RESULTS, args.dataset + (f"_{args.part}" if args.part != "eval" else "")
                           + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump({"args": vars(args), "context_paras": k,
                   "retriever": RetrieverConfig().to_dict(),
                   "question_ids": [e.id for e in exs]}, f, indent=1)
    cache: Dict = {}
    for system in args.systems.split(","):
        run_system(system, exs, os.path.join(out_dir, f"{system}.jsonl"), k, cache)


if __name__ == "__main__":
    main()
