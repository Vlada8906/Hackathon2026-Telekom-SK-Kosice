"""Retrieval over MedCaseReasoning + MedText, used to ground the prompt.

The corpus is 13k cases; a full TF-IDF index over `case_prompt` fits in memory
comfortably and gives the engine real precedents instead of bare intuition.
No embedding API needed, so retrieval works offline too.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

from drhouse.loaders.medcase import CaseReasoning, iter_case_reasonings
from drhouse.loaders.medtext import MedTextCase, iter_medtext

_WORD = re.compile(r"[a-z][a-z'-]{2,}")

_STOP = frozenset(
    """a an and are as at be been being by for from had has have he her his in
    is it its of on or she that the their them they this to was were which who
    will with without patient patients year old case presented presentation
    history showed shows report reports""".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


@dataclass
class Retrieved:
    text: str
    payload: dict
    score: float


class TfidfIndex:
    """Minimal TF-IDF cosine index — dependency free and fast to build."""

    def __init__(self, docs: Sequence[str], payloads: Sequence[dict]):
        self.docs = docs
        self.payloads = payloads
        self._doc_tokens = [Counter(tokenize(d)) for d in docs]
        self._n = len(docs) or 1

        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            df.update(tokens.keys())
        self._idf = {term: math.log((1 + self._n) / (1 + c)) + 1.0 for term, c in df.items()}
        self._vectors = [self._vectorize(t) for t in self._doc_tokens]

    def _vectorize(self, tokens: Counter[str]) -> dict[str, float]:
        vec = {t: c * self._idf.get(t, 1.0) for t, c in tokens.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = 3, min_score: float = 0.02) -> list[Retrieved]:
        qvec = self._vectorize(Counter(tokenize(query)))
        if not qvec:
            return []

        scored: list[tuple[float, int]] = []
        for i, dvec in enumerate(self._vectors):
            # Iterate the smaller dict for speed.
            small, big = (qvec, dvec) if len(qvec) < len(dvec) else (dvec, qvec)
            score = sum(v * big.get(t, 0.0) for t, v in small.items())
            if score >= min_score:
                scored.append((score, i))

        scored.sort(reverse=True)
        return [
            Retrieved(text=self.docs[i], payload=self.payloads[i], score=score)
            for score, i in scored[:k]
        ]


@lru_cache(maxsize=1)
def _case_index() -> TfidfIndex:
    docs, payloads = [], []
    for case in iter_case_reasonings("train"):
        docs.append(case.case_prompt)
        payloads.append(
            {
                "kind": "case_report",
                "diagnosis": case.final_diagnosis,
                "reasoning": " ".join(case.numbered_reasoning()),
                "title": case.title,
                "pmcid": case.pmcid,
            }
        )
    return TfidfIndex(docs, payloads)


@lru_cache(maxsize=1)
def _medtext_index() -> TfidfIndex:
    docs, payloads = [], []
    for case in iter_medtext():
        docs.append(case.prompt)
        payloads.append(
            {
                "kind": "textbook",
                "diagnosis": "",
                "reasoning": case.completion,
                "misdirection": case.has_misdirection,
            }
        )
    return TfidfIndex(docs, payloads)


def retrieve(vignette: str, k: int = 3, include_medtext: bool = True) -> list[Retrieved]:
    """Find precedent cases similar to the vignette."""
    results = _case_index().search(vignette, k=k)
    if include_medtext:
        results += _medtext_index().search(vignette, k=max(1, k // 2))
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:k]


def as_examples(retrieved: Iterable[Retrieved]) -> list[dict]:
    """Shape retrieved hits for `prompts.few_shot_block`."""
    out = []
    for hit in retrieved:
        payload = hit.payload
        out.append(
            {
                "vignette": hit.text,
                "reasoning": payload.get("reasoning", "")[:900],
                "diagnosis": payload.get("diagnosis", "") or "(see reasoning)",
            }
        )
    return out
