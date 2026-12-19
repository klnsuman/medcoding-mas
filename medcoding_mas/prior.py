"""Classifier prior: a pluggable upstream multi-label model for the cascade.

Any model that maps a note to its top-k ICD-10-CM codes with probabilities can plug in here, for example a
trained Mamba or attention classifier running elsewhere. Two public stand-ins ship with the repo:

  JsonPrior   reads precomputed predictions from a JSON file, so an external model never has to be imported:
                  {"<note_id>": [{"code": "E11.22", "prob": 0.97}, ...], ...}
              (a list of [code, prob] pairs per note also works)
  KnnPrior    a tiny TF-IDF nearest-neighbour model fitted on labelled notes. It never uses a note to predict
              itself (built-in leave-one-out), so dev numbers are not memorised. With 11 training notes it is a
              plumbing stand-in, not a real classifier: it can only predict codes it has seen.

The cascade (see orchestrator.n_plan) only *trusts* a prior code when its probability clears a threshold AND
the note has a grounded finding that supports it. Everything else is a hint for the agents.
"""
from __future__ import annotations

import glob
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .kb import expand_abbrev, tokenize
from .schemas import Note


@dataclass
class CascadeConfig:
    """Thresholds for trusting the prior. Defaults are placeholders, not tuned values: set them from a
    calibration curve of the real classifier on held-out data (see DESIGN.md, section 7)."""
    accept_prob: float = 0.9       # prior probability needed before a code may skip the Navigator
    min_evidence: float = 0.6      # Navigator's lexical evidence score the grounded finding must reach
    top_k: int = 5                 # prior codes passed to the Navigator as extra candidates
    candidate_evidence: float = 0.3  # a prior code joins a finding's candidate list only with this much evidence
    flag_disagreements: bool = True  # Navigator picked something else while a confident prior code fit the finding


class ClassifierPrior(Protocol):
    name: str

    def predict(self, note: Note, k: int = 5) -> list[tuple[str, float]]:
        """Top-k (code, probability) pairs for this note, best first."""
        ...


class JsonPrior:
    name = "json"

    def __init__(self, path: str):
        with open(path) as f:
            raw = json.load(f)
        self.preds: dict[str, list[tuple[str, float]]] = {}
        for nid, items in raw.items():
            if nid.startswith("_"):          # metadata, e.g. "_about"
                continue
            pairs = []
            for it in items:
                code, prob = (it["code"], it["prob"]) if isinstance(it, dict) else (it[0], it[1])
                pairs.append((str(code), float(prob)))
            self.preds[nid] = sorted(pairs, key=lambda x: -x[1])

    def predict(self, note: Note, k: int = 5) -> list[tuple[str, float]]:
        return self.preds.get(note.note_id, [])[:k]


class KnnPrior:
    """prob(code) = similarity-weighted share of the nearest training notes that carry the code."""
    name = "knn"

    def __init__(self, notes: list[Note], neighbours: int = 3):
        self.neighbours = neighbours
        self.train = [(n.note_id, self._tf(n.text), set(n.gold_codes)) for n in notes if n.gold_codes]
        df = Counter(t for _, tf, _ in self.train for t in tf)
        n = len(self.train) or 1
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self.vecs = [(nid, self._vec(tf), codes) for nid, tf, codes in self.train]

    @classmethod
    def from_dir(cls, path: str, neighbours: int = 3) -> "KnnPrior":
        notes = []
        for p in sorted(glob.glob(os.path.join(path, "*.json"))):
            with open(p) as f:
                d = json.load(f)
            text = d.get("text") or "\n\n".join(x["text"] for x in d.get("documents", []))
            notes.append(Note(d.get("account_id") or d["note_id"], text, d.get("setting", "outpatient"),
                              d.get("gold_codes", [])))
        return cls(notes, neighbours)

    @staticmethod
    def _tf(text: str) -> Counter:
        return Counter(tokenize(expand_abbrev(text)))

    def _vec(self, tf: Counter) -> dict[str, float]:
        v = {t: c * self.idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def predict(self, note: Note, k: int = 5) -> list[tuple[str, float]]:
        text = note.text or "\n\n".join(d.text for d in note.documents)
        q = self._vec(self._tf(text))
        sims = sorted(((sum(w * v.get(t, 0.0) for t, w in q.items()), codes)
                       for nid, v, codes in self.vecs if nid != note.note_id),   # leave-one-out
                      key=lambda x: -x[0])[:self.neighbours]
        total = sum(s for s, _ in sims)
        if total <= 0:
            return []
        score = Counter()
        for s, codes in sims:
            for c in codes:
                score[c] += s / total
        return sorted(((c, round(p, 3)) for c, p in score.items()), key=lambda x: (-x[1], x[0]))[:k]


def get_prior(spec: str | None) -> ClassifierPrior | None:
    """'none' | 'knn:<dir of labelled notes>' | 'json:<file>'."""
    if not spec or spec == "none":
        return None
    kind, _, arg = spec.partition(":")
    if kind == "knn":
        return KnnPrior.from_dir(arg or "data/notes")
    if kind == "json":
        return JsonPrior(arg)
    raise ValueError(f"unknown prior {spec!r}: use none, knn:<dir> or json:<file>")
