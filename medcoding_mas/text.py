"""Light clinical-text utilities: sections, sentences, assertion status, attributes.

These are deterministic helpers. The LLM extractor uses them to *ground* and
*double-check* what the model says; the offline mock extractor uses them as its
whole logic.
"""
from __future__ import annotations

import difflib
import re

SECTION_RE = re.compile(r"^\s*([A-Za-z][A-Za-z /&]{1,40}):", re.M)
ASSESSMENT_SECTIONS = {"assessment", "assessment and plan", "a/p", "impression", "diagnoses", "diagnosis",
                       "final diagnosis", "discharge diagnoses", "plan"}
FAMILY_SECTIONS = {"family history", "fh", "fhx"}
HISTORY_SECTIONS = {"past medical history", "pmh", "medical history"}

NEG_PRE = ["no", "denies", "denied", "negative for", "without evidence of", "no evidence of", "absence of",
           "ruled out", "not", "free of", "resolved"]
UNCERTAIN = ["rule out", "r/o", "possible", "probable", "suspected", "suspect", "likely", "concern for",
             "versus", "vs", "questionable", "query", "cannot exclude", "presumed"]
HISTORICAL = ["former", "ex-", "previous", "prior", "remote", "past", "quit", "s/p", "status post"]
FAMILY = ["family history of", "fh of", "mother", "father", "brother", "sister", "sibling", "grandmother",
          "grandfather", "maternal", "paternal"]
TERMINATORS = re.compile(r"[.;:]|\bbut\b|\bhowever\b|\bwhich\b")


def sections(text: str) -> list[tuple[str, int, int]]:
    """Return (section_name_lower, start, end) spans. Text before the first header is 'body'."""
    heads = [(m.group(1).strip().lower(), m.start(), m.end()) for m in SECTION_RE.finditer(text)]
    out = []
    if not heads or heads[0][1] > 0:
        out.append(("body", 0, heads[0][1] if heads else len(text)))
    for i, (name, s, e) in enumerate(heads):
        end = heads[i + 1][1] if i + 1 < len(heads) else len(text)
        out.append((name, e, end))
    return out


def section_at(text: str, pos: int) -> str:
    for name, s, e in sections(text):
        if s <= pos < e:
            return name
    return "body"


def sentence_bounds(text: str, pos: int) -> tuple[int, int]:
    """Clause containing pos: bounded by . ; newline (keeps comma-separated lists together)."""
    left = max(text.rfind(c, 0, pos) for c in ".;\n:")
    right_candidates = [text.find(c, pos) for c in ".;\n"]
    right_candidates = [r for r in right_candidates if r != -1]
    right = min(right_candidates) if right_candidates else len(text)
    # don't split on the dot of "E. coli"
    return left + 1, right


def _has_cue(window: str, cues: list[str]) -> bool:
    w = " " + re.sub(r"[^a-z0-9/\- ]", " ", window.lower()) + " "
    return any(re.search(r"(?<![a-z])" + re.escape(c) + r"(?![a-z])", w) for c in cues)


def assertion(text: str, start: int, end: int) -> str:
    """NegEx-style assertion for the mention text[start:end]."""
    sec = section_at(text, start)
    s, _ = sentence_bounds(text, start)
    pre = text[s:start]
    # a cue only scopes forward until a terminator or a comma-list break of > 6 words
    pre = TERMINATORS.split(pre)[-1]
    mention = text[start:end]
    if sec in FAMILY_SECTIONS or _has_cue(pre + " " + mention, FAMILY[:2]) or _has_cue(pre, FAMILY[2:]):
        return "family"
    if _has_cue(pre, UNCERTAIN) or _has_cue(mention, ["rule out", "r/o", "possible", "probable", "suspected"]):
        return "uncertain"
    last_comma = pre.rfind(",")
    near = pre[last_comma + 1:] if last_comma != -1 else pre
    lead = " ".join(mention.split()[:2])          # cue words captured inside the mention ("Denies chest pain")
    near = near + " " + lead
    if _has_cue(near, NEG_PRE) or _has_cue(pre, ["denies", "negative for", "no evidence of"]):
        return "negated"
    if _has_cue(near + " " + mention, HISTORICAL):
        return "historical"
    return "present"


LAT_RE = {"right": re.compile(r"\b(right|rt)\b", re.I), "left": re.compile(r"\b(left|lt)\b", re.I),
          "bilateral": re.compile(r"\bbilateral\b", re.I)}
ENC_RE = {"subsequent": re.compile(r"\b(subsequent|follow[- ]?up visit|routine healing)\b", re.I),
          "sequela": re.compile(r"\bsequela", re.I),
          "initial": re.compile(r"\b(initial encounter|initial|new injury|acute injury)\b", re.I)}
ATTR_WORDS = ["acute on chronic", "acute", "chronic", "closed", "open", "displaced", "nondisplaced", "recurrent",
              "single episode", "mild", "moderate", "severe", "intermittent", "persistent", "systolic", "diastolic",
              "with hyperglycemia", "with hypoglycemia", "without perforation", "with perforation", "intractable",
              "not intractable", "without aura", "with aura", "without status migrainosus", "stage 1", "stage 2",
              "stage 3a", "stage 3b", "stage 3", "stage 4", "stage 5", "uncomplicated", "exacerbation"]


def attributes(window: str) -> dict:
    lat = next((k for k, r in LAT_RE.items() if r.search(window)), None)
    enc = next((k for k, r in ENC_RE.items() if r.search(window)), None)
    low = window.lower()
    attrs = [a for a in ATTR_WORDS if re.search(r"(?<![a-z])" + re.escape(a) + r"(?![a-z])", low)]
    return {"laterality": lat, "encounter": enc, "attributes": attrs}


def ground(text: str, quote: str, hint_start: int = 0) -> tuple[int, int] | None:
    """Find the quote in the note. Exact (case-insensitive) first, then fuzzy >= 0.85. None = ungrounded."""
    if not quote or not quote.strip():
        return None
    low, q = text.lower(), quote.lower().strip()
    i = low.find(q, hint_start)
    if i == -1:
        i = low.find(q)
    if i != -1:
        return i, i + len(q)
    # fuzzy: slide a window of the same length
    n = len(q)
    best, best_i = 0.0, -1
    for j in range(0, max(1, len(low) - n + 1), max(1, n // 4)):
        r = difflib.SequenceMatcher(None, q, low[j:j + n]).ratio()
        if r > best:
            best, best_i = r, j
    if best >= 0.85:
        return best_i, best_i + n
    return None


LEAD_FILLERS = re.compile(r"^(?:(?:patient|pt|he|she|they)\s+(?:has|have|had|with|presents with|reports|is|are)\s+|"
                          r"(?:presents with|presenting with|complains of|c/o|dx|diagnosis|diagnosed with|"
                          r"known|also|now|currently|on|and|with|hx of|history of|h/o)\s+)+", re.I)


def chunk_mentions(text: str) -> list[tuple[str, int, int]]:
    """Split the note into candidate mention phrases with offsets (offline extractor only)."""
    out = []
    for m in re.finditer(r"[^.;:\n,]+", text.replace("E. coli", "E_ coli")):
        frag = m.group(0)
        # further split on ' and ' unless inside a code-like combination ("diabetes with ckd and ...")
        pieces, pos = [], m.start()
        for part in re.split(r"(\band\b|\bplus\b)", frag):
            if part.strip() in ("and", "plus") or not part.strip():
                pos += len(part)
                continue
            pieces.append((part, pos))
            pos += len(part)
        for part, p in pieces:
            lead = len(part) - len(part.lstrip())
            core = part.strip()
            f = LEAD_FILLERS.match(core)
            if f:
                lead += f.end()
                core = core[f.end():]
            core = core.strip()
            if len(core) < 3:
                continue
            s = p + lead
            out.append((text[s:s + len(core)], s, s + len(core)))
    return out
