"""Dataset loaders (HotpotQA distractor dev, MuSiQue-Ans dev) and splits.

Splits
  The dev file is shuffled once with a fixed seed. The *eval* split is the
  first N items of that permutation; the *tune* split is taken from the end
  of the permutation, so the two never overlap. All hyper-parameters are
  chosen on the tune split only.

  The permutation is identical to ``random.seed(seed); random.shuffle(data)``,
  which is what the legacy runner used, so legacy and new systems are scored
  on exactly the same questions.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
PATHS = {
    "hotpotqa": os.path.join(DATA_DIR, "hotpot_dev_distractor_v1.json"),
    "musique": os.path.join(DATA_DIR, "musique_ans_v1.0_dev.jsonl"),
}


@dataclass
class Example:
    id: str
    dataset: str
    question: str
    answers: List[str]                       # gold answer + aliases
    qtype: str                               # bridge / comparison / 2hop / 3hop ...
    paragraphs: List[Tuple[str, Sequence[str]]]   # (title, sentences) or (title, text)
    sentence_split: bool                     # True if paragraphs are pre-split
    sp_pids: Set[int] = field(default_factory=set)
    sp_sents: Set[Tuple[int, int]] = field(default_factory=set)   # (pid, sent idx)

    @property
    def answer(self) -> str:
        return self.answers[0]


def _load_hotpot(path: str) -> List[Example]:
    out = []
    for item in json.load(open(path, encoding="utf-8")):
        titles = [t for t, _ in item["context"]]
        title_pid = {t: i for i, t in enumerate(titles)}
        sp_sents = {(title_pid[t], i) for t, i in item["supporting_facts"] if t in title_pid}
        out.append(Example(
            id=item["_id"], dataset="hotpotqa", question=item["question"],
            answers=[item["answer"]], qtype=item["type"],
            paragraphs=[(t, s) for t, s in item["context"]], sentence_split=True,
            sp_pids={p for p, _ in sp_sents}, sp_sents=sp_sents))
    return out


def _load_musique(path: str) -> List[Example]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            paras = [(p["title"], p["paragraph_text"]) for p in d["paragraphs"]]
            out.append(Example(
                id=d["id"], dataset="musique", question=d["question"],
                answers=[d["answer"]] + list(d.get("answer_aliases") or []),
                qtype=d["id"].split("__")[0],
                paragraphs=paras, sentence_split=False,
                sp_pids={i for i, p in enumerate(d["paragraphs"]) if p["is_supporting"]}))
    return out


def load(dataset: str, path: Optional[str] = None) -> List[Example]:
    path = path or PATHS[dataset]
    if not os.path.exists(path):
        raise FileNotFoundError(f"{dataset} file not found: {path} (see README: Data)")
    return _load_hotpot(path) if dataset == "hotpotqa" else _load_musique(path)


def split(examples: List[Example], n: int, seed: int = 42, part: str = "eval") -> List[Example]:
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    if part == "eval":
        chosen = order[:n]
    elif part == "tune":
        chosen = order[-n:]
    else:
        raise ValueError(part)
    return [examples[i] for i in chosen]


def to_document(ex: Example):
    from parser.document import Document
    if ex.sentence_split:
        return Document.from_hotpot(ex.paragraphs)
    return Document.from_raw_paragraphs(ex.paragraphs)
