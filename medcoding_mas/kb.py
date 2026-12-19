"""ICD-10-CM knowledge base built only from public data.

Source: the `simple_icd_10_cm` package, which bundles the CDC/NCHS ICD-10-CM
tabular list (public domain): descriptions, hierarchy, inclusion terms and the
instructional notes (Excludes1, Use additional code, Code first, 7th characters).

Provides:
  * hierarchy helpers (children, ancestors, billable = leaf)
  * a small pure-Python BM25 index over descriptions + inclusion terms
  * parsed instructional notes as machine-checkable code references
"""
from __future__ import annotations

import math
import os
import pickle
import re
from collections import Counter, defaultdict
from functools import lru_cache

import simple_icd_10_cm as cm

STOP = set("""a an and as at by for from in into is of on or the to with due than other
classified elsewhere nec nos specified type""".split())
# Words that, in a child description, mean "the default when the note says nothing more".
DEFAULT_TOKENS = {"unspecified", "without", "uncomplicated", "unsp"}

ABBREV = {
    "t2dm": "type 2 diabetes mellitus", "dm2": "type 2 diabetes mellitus", "t1dm": "type 1 diabetes mellitus",
    "dm": "diabetes mellitus", "htn": "hypertension", "ckd": "chronic kidney disease",
    "chf": "congestive heart failure", "hf": "heart failure", "hfref": "systolic heart failure",
    "hfpef": "diastolic heart failure", "copd": "chronic obstructive pulmonary disease",
    "uti": "urinary tract infection", "mdd": "major depressive disorder", "gad": "generalized anxiety disorder",
    "cap": "community acquired pneumonia", "rlq": "right lower quadrant", "llq": "left lower quadrant",
    "afib": "atrial fibrillation", "mi": "myocardial infarction", "esrd": "end stage renal disease",
    "sob": "shortness of breath", "hx": "history", "h/o": "history of", "fx": "fracture",
    "e. coli": "escherichia coli e coli", "e.coli": "escherichia coli e coli",
    "cancer": "cancer malignant neoplasm", "carcinoma": "carcinoma malignant neoplasm",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")
BARE_CODE_RE = re.compile(r"\b([A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{0,4})?)(-?)\b")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


def expand_abbrev(text: str) -> str:
    out = " " + text.lower() + " "
    for k in sorted(ABBREV, key=len, reverse=True):
        out = re.sub(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", ABBREV[k], out)
    out = re.sub(r"\bdiabetes\b(?!\s+(mellitus|insipidus))", "diabetes mellitus", out)
    out = re.sub(r"\bdiabetic\b(?!\s+(mellitus))", "diabetic", out)
    out = out.replace("-", " ")
    return re.sub(r"\s+", " ", out).strip()


class CodeRef:
    """A reference parsed from an instructional note: a code, a prefix (E10.-) or a range (I10-I16)."""

    def __init__(self, raw: str):
        self.raw = raw.strip()
        r = self.raw.replace(" ", "")
        m = re.fullmatch(r"([A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{0,4})?)-([A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{0,4})?)-?", r)
        if m:
            self.kind, self.lo, self.hi = "range", m.group(1).rstrip("."), m.group(2).rstrip(".")
        elif r.endswith("-"):
            self.kind, self.lo, self.hi = "prefix", r.rstrip("-").rstrip("."), None
        else:
            self.kind, self.lo, self.hi = "code", r, None

    def matches(self, code: str) -> bool:
        c = code.replace(".", "")
        lo = self.lo.replace(".", "")
        if self.kind == "code":
            return c.startswith(lo)          # a referenced code covers its own children
        if self.kind == "prefix":
            return c.startswith(lo)
        hi = self.hi.replace(".", "")
        head = c[: max(len(lo), len(hi))]
        return lo <= head <= hi or c.startswith(hi)

    def __repr__(self):
        return f"CodeRef({self.raw})"


_REF_PART = re.compile(r"[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{0,4})?(?:-|\.-|-[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{0,4})?-?)?")


def parse_refs(notes: list[str] | str) -> list[CodeRef]:
    """Pull code references such as (E10.-), (I10-I16), (N18.1-N18.4, N18.9) out of note text."""
    if isinstance(notes, str):
        notes = [notes]
    refs = []
    for n in notes:
        for m in re.finditer(r"\(([^()]*)\)", n):
            for part in m.group(1).split(","):
                part = part.strip().replace(" ", "")
                if _REF_PART.fullmatch(part):
                    refs.append(CodeRef(part))
    return refs


class ICD10KB:
    def __init__(self, cache_dir: str | None = None):
        self.cache_dir = cache_dir or os.path.join(os.path.dirname(__file__), "..", ".cache")
        self._build_index()

    # ---------- hierarchy ----------
    @staticmethod
    def valid(code: str) -> bool:
        return cm.is_valid_item(code)

    @staticmethod
    def describe(code: str) -> str:
        return cm.get_description(code) if cm.is_valid_item(code) else ""

    @staticmethod
    def is_billable(code: str) -> bool:
        return cm.is_valid_item(code) and cm.is_leaf(code) and not cm.is_chapter_or_block(code)

    @staticmethod
    def children(code: str) -> list[str]:
        return cm.get_children(code)

    @staticmethod
    def ancestors(code: str) -> list[str]:
        return cm.get_ancestors(code)

    @staticmethod
    def category(code: str) -> str:
        return code.split(".")[0][:3]

    @staticmethod
    def chapter_letter(code: str) -> str:
        return code[0]

    @lru_cache(maxsize=50000)
    def leaf_descendants(self, code: str) -> tuple:
        if cm.is_leaf(code):
            return (code,)
        return tuple(d for d in cm.get_descendants(code) if cm.is_leaf(d))

    # ---------- instructional notes (own + inherited from ancestors) ----------
    def _inherited(self, code: str, getter) -> list[tuple[str, str]]:
        out = []
        for c in [code] + self.ancestors(code):
            try:
                v = getter(c)
            except Exception:
                v = None
            if not v:
                continue
            for item in (v if isinstance(v, list) else [v]):
                out.append((c, item))
        return out

    def excludes1(self, code: str) -> list[tuple[str, str, list[CodeRef]]]:
        return [(src, note, parse_refs(note)) for src, note in self._inherited(code, cm.get_excludes1)]

    def use_additional(self, code: str) -> list[tuple[str, str, list[CodeRef]]]:
        return [(src, note, parse_refs(note)) for src, note in self._inherited(code, cm.get_use_additional_code)]

    def code_first(self, code: str) -> list[tuple[str, str, list[CodeRef]]]:
        return [(src, note, parse_refs(note)) for src, note in self._inherited(code, cm.get_code_first)]

    def full_text(self, code: str) -> str:
        """Description plus ancestors' descriptions (gives leaf context like 'Type 2 diabetes')."""
        parts = [self.describe(code)]
        parts += [self.describe(a) for a in self.ancestors(code) if not cm.is_chapter_or_block(a)]
        return " | ".join(parts)

    # ---------- BM25 index ----------
    def _build_index(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        path = os.path.join(self.cache_dir, "bm25_v1.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.codes, self.doc_tf, self.doc_len, self.df, self.avgdl = pickle.load(f)
            return
        codes, doc_tf, doc_len, df = [], [], [], Counter()
        for c in cm.get_all_codes(with_dots=True):
            if cm.is_chapter_or_block(c):
                continue
            text = cm.get_description(c)
            try:
                incl = cm.get_inclusion_term(c)
            except Exception:
                incl = []
            if incl:
                text += " " + " ".join(incl)
            toks = tokenize(text)
            tf = Counter(toks)
            codes.append(c)
            doc_tf.append(dict(tf))
            doc_len.append(len(toks))
            df.update(tf.keys())
        self.codes, self.doc_tf, self.doc_len, self.df = codes, doc_tf, doc_len, dict(df)
        self.avgdl = sum(doc_len) / len(doc_len)
        with open(path, "wb") as f:
            pickle.dump((self.codes, self.doc_tf, self.doc_len, self.df, self.avgdl), f)

    def idf(self, tok: str) -> float:
        n = len(self.codes)
        d = self.df.get(tok, 0)
        return math.log(1 + (n - d + 0.5) / (d + 0.5))

    @property
    def postings(self):
        if not hasattr(self, "_postings"):
            p = defaultdict(list)
            for i, tf in enumerate(self.doc_tf):
                for t in tf:
                    p[t].append(i)
            self._postings = p
        return self._postings

    def search(self, query: str, k: int = 20, prefix: str | None = None) -> list[tuple[str, float]]:
        q = tokenize(expand_abbrev(query))
        if not q:
            return []
        k1, b = 1.2, 0.75
        scores = defaultdict(float)
        for t in set(q):
            idf = self.idf(t)
            for i in self.postings.get(t, ()):
                tf = self.doc_tf[i][t]
                dl = self.doc_len[i]
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / self.avgdl))
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        out = []
        for i, s in ranked:
            c = self.codes[i]
            if prefix and not c.startswith(prefix):
                continue
            out.append((c, s))
            if len(out) >= k:
                break
        return out

    def coverage(self, query: str, code: str) -> float:
        """Share of the query's informative tokens (idf-weighted) found in the code's full text."""
        q = set(tokenize(expand_abbrev(query)))
        if not q:
            return 0.0
        d = set(tokenize(self.full_text(code)))
        w = {t: self.idf(t) for t in q}
        tot = sum(w.values()) or 1.0
        return sum(v for t, v in w.items() if t in d) / tot

    @property
    def data_version(self) -> str:
        try:
            from importlib.metadata import version
            return f"simple_icd_10_cm {version('simple_icd_10_cm')} (CDC/NCHS ICD-10-CM tabular list)"
        except Exception:
            return "simple_icd_10_cm (CDC/NCHS ICD-10-CM tabular list)"


_KB = None


def get_kb() -> ICD10KB:
    global _KB
    if _KB is None:
        _KB = ICD10KB()
    return _KB
