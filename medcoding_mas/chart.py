"""Multi-document charts: one account (encounter) with any number of documents of different note types.

    NoteTypePolicy  note-type trust and reading limits. The values below are PLACEHOLDERS for a demo, not any
                    organisation's list: load your own with NoteTypePolicy.from_json(path).
    reading_plan    which documents to read, in what order, within max_documents
    merge_findings  one finding per condition across documents; the most trusted note type wins conflicts

Trust is used three ways: (1) reading order when a chart has more documents than the limit, (2) which document
wins when two disagree (physician "pneumonia" vs triage "possible pneumonia"), and (3) a diagnosis found only in
low-trust documents (triage, nursing) is not auto-accepted, because codes are assigned from provider
documentation (OGCR I.B.14 lists the few exceptions, such as BMI and pressure-ulcer stage).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .kb import expand_abbrev, tokenize
from .schemas import Document, Finding

# PLACEHOLDER trust values for the synthetic demo charts. Replace with your own note-type list.
DEFAULT_TRUST = {
    "ed_physician": 1.0, "discharge_summary": 1.0, "attending": 1.0, "consult": 0.9, "procedure": 0.9,
    "operative": 0.9, "physician_assistant": 0.9, "nurse_practitioner": 0.9, "radiology": 0.7,
    "pathology": 0.7, "lab": 0.6, "nursing": 0.4, "triage": 0.3,
}
# OGCR I.B.14: these may be taken from other clinicians' documentation (BMI, pressure ulcer stage, ...)
NON_PROVIDER_OK = ("Z68", "L89")
CUE_WORDS = {"possible", "probable", "suspected", "suspect", "likely", "rule", "out", "r", "o", "concern",
             "no", "denies", "denied", "history", "of", "hx", "pmh", "known", "per", "patient", "pt", "states",
             "reports", "reported"}


@dataclass
class NoteTypePolicy:
    trust: dict = field(default_factory=lambda: dict(DEFAULT_TRUST))
    default_trust: float = 0.5           # note types not in the map
    min_trust_to_code: float = 0.6       # below this, a finding needs a more trusted document to be auto-accepted
    max_documents: int = 20              # reading limit per chart; the rest are skipped and the chart goes to review

    @classmethod
    def from_json(cls, path: str) -> "NoteTypePolicy":
        with open(path) as f:
            d = json.load(f)
        return cls(**d)

    def trust_of(self, note_type: str) -> float:
        return float(self.trust.get((note_type or "").lower(), self.default_trust))


def reading_plan(docs: list[Document], policy: NoteTypePolicy) -> tuple[list[Document], list[Document]]:
    """Most trusted note types first, original order within a type; read up to max_documents."""
    order = sorted(range(len(docs)), key=lambda i: (-policy.trust_of(docs[i].note_type), i))
    ranked = [docs[i] for i in order]
    return ranked[:policy.max_documents], ranked[policy.max_documents:]


def chart_text(docs: list[Document]) -> tuple[str, dict[str, int]]:
    """Join documents under header lines; returns the text and each document's start offset."""
    parts, starts, pos = [], {}, 0
    for d in docs:
        head = f"[{d.doc_id} | {d.note_type}]\n"
        starts[d.doc_id] = pos + len(head)
        parts.append(head + d.text.rstrip() + "\n\n")
        pos += len(parts[-1])
    return "".join(parts), starts


def condition_key(f: Finding) -> tuple:
    toks = frozenset(t for t in tokenize(expand_abbrev(f.concept)) if t not in CUE_WORDS)
    return toks, f.laterality


def merge_findings(findings: list[Finding], audit) -> list[Finding]:
    """Collapse the same condition stated in several documents into the finding(s) of the most trusted one.

    Two findings from different documents are the same condition when their content words (cue words such as
    "possible" or "history of" removed) are equal or one set contains the other, with the same laterality:
    triage "possible pneumonia" and physician "community-acquired pneumonia". Findings within one document are
    never merged, so a single note behaves exactly as before."""
    keys = [condition_key(f) for f in findings]
    parent = list(range(len(findings)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (ti, li) in enumerate(keys):
        for j in range(i + 1, len(findings)):
            tj, lj = keys[j]
            if findings[i].doc_id != findings[j].doc_id and ti and tj and li == lj and (ti <= tj or tj <= ti):
                parent[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(findings)):
        groups.setdefault(find(i), []).append(i)
    keep = []
    for idx in groups.values():
        fs = [findings[i] for i in idx]
        docs = {f.doc_id for f in fs}
        if len(docs) <= 1:
            keep += fs
            continue
        best = max(idx, key=lambda i: (findings[i].trust, -i))
        bd = findings[best].doc_id
        winners = [f for f in fs if f.doc_id == bd]
        losers = [f for f in fs if f.doc_id != bd]
        for w in winners:
            w.also_in = sorted({l.doc_id for l in losers} | set(w.also_in))
        assertions = {f.assertion for f in fs}
        audit.log("supervisor", "merge", concept=findings[best].concept, kept=[w.fid for w in winners],
                  dropped=[l.fid for l in losers], from_docs=sorted(docs),
                  conflict=(sorted(assertions) if len(assertions) > 1 else None),
                  resolved_by=f"{findings[best].note_type} (trust {findings[best].trust})")
        keep += winners
    return sorted(keep, key=lambda f: f.start)
