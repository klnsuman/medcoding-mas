"""Deterministic guideline engine.

Two jobs, both cheap, explainable and run before any LLM critic:
  1. combine()  - apply ICD-10-CM combination conventions (the 'with' presumption, hypertension
                  combination categories, type 1 vs Z79.4 ...).
  2. check()    - emit Issues (block / warn / info) with a rule id and a guideline citation.

Citations refer to sections of the public ICD-10-CM Official Guidelines for Coding and Reporting
(OGCR) and to tabular instructional notes. They are pointers for a reviewer, not legal text;
verify against the guideline year you code to.
"""
from __future__ import annotations

from .kb import ICD10KB
from .schemas import CodeChoice, Finding, Issue

# Symptoms routinely part of a disease process (OGCR I.B.5). Illustrative, not exhaustive:
# unmapped symptom+diagnosis pairs are routed to review, not silently dropped.
INTEGRAL = {
    "J1": {"R50", "R05", "R06", "R09"},       # pneumonia / influenza: fever, cough, dyspnoea
    "J2": {"R50", "R05", "R06"},
    "K35": {"R10", "R11", "R50"},             # appendicitis: abdominal pain, nausea/vomiting, fever
    "N39": {"R30", "R35", "R39"},             # UTI: dysuria, frequency, urgency
    "N30": {"R30", "R35", "R39"},
    "I21": {"R07"},
    "I50": {"R06", "R60"},                    # heart failure: dyspnoea, oedema
    "I11": {"R06", "R60"},
    "I13": {"R06", "R60"},                           # MI: chest pain
    "I20": {"R07"},
    "G43": {"R51", "R11"},                    # migraine: headache, nausea
    "E1": {"R35", "R63"},                     # diabetes: polyuria, polydipsia
    "S": {"M79", "M25", "R52"},               # injuries: pain at site
}

DEFINITIVE_EXCLUDE_PREFIX = ("R", "Z", "V", "W", "X", "Y")


def _has_sided_siblings(kb: ICD10KB, code: str) -> bool:
    anc = kb.ancestors(code)
    if not anc:
        return False
    sibs = kb.children(anc[0])
    return any(("right" in kb.describe(x).lower() or "left" in kb.describe(x).lower()) for x in sibs)


def _cat(code: str) -> str:
    return code.split(".")[0]


def _stage(n18: str) -> str:
    return n18.replace(".", "")[3:4] if n18.startswith("N18") else ""


def _merge(kb: ICD10KB, code: str, parts: list[CodeChoice], rule: str) -> CodeChoice:
    fids = sorted({f for p in parts for f in p.finding_ids})
    return CodeChoice(code=code, description=kb.describe(code), finding_ids=fids, path=[code],
                      decisiveness=min(p.decisiveness for p in parts), source="guideline_rule",
                      rule_ids=[rule], reasons=[f"combined from {', '.join(p.code for p in parts)}"],
                      anchor_ids=list(parts[0].finding_ids))


def combine(choices: list[CodeChoice], findings: dict[str, Finding], kb: ICD10KB) -> tuple[list[CodeChoice], list[dict]]:
    log = []
    by = lambda pred: [c for c in choices if pred(c.code)]
    out = list(choices)

    def replace(old: list[CodeChoice], new: CodeChoice, rule: str, cite: str):
        nonlocal out
        out = [c for c in out if c not in old] + [new]
        log.append({"rule": rule, "citation": cite, "from": [o.code for o in old], "to": new.code})

    ckd = by(lambda c: c.startswith("N18"))
    hf = by(lambda c: c.startswith("I50"))
    htn = by(lambda c: c == "I10")
    # --- Hypertension combinations (presumed causal link) ---
    if htn and (ckd or hf):
        late = any(_stage(c.code) in ("5", "6") for c in ckd)
        if ckd and hf:
            code, rule, cite = ("I13.2" if late else "I13.0"), "HTN_HEART_CKD", "OGCR I.C.9.a.3"
        elif hf:
            code, rule, cite = "I11.0", "HTN_HEART", "OGCR I.C.9.a.1"
        else:
            code, rule, cite = ("I12.0" if late else "I12.9"), "HTN_CKD", "OGCR I.C.9.a.2"
        replace(htn, _merge(kb, code, htn + ckd + hf, rule), rule, cite)

    # --- Diabetes + CKD: 'with' convention presumes the link ---
    for prefix in ("E10", "E11", "E13"):
        dm = [c for c in out if c.code.startswith(prefix)]
        if dm and ckd and not any(c.code == f"{prefix}.22" for c in dm):
            generic = [c for c in dm if c.code in (f"{prefix}.9", f"{prefix}.8")]
            new = _merge(kb, f"{prefix}.22", (generic or dm[:1]) + ckd, "DM_CKD_WITH")
            replace(generic, new, "DM_CKD_WITH", "OGCR I.A.15 ('with' convention), I.C.4.a")
        dm = [c for c in out if c.code.startswith(prefix)]
        if any(c.code != f"{prefix}.9" for c in dm):
            redundant = [c for c in dm if c.code == f"{prefix}.9"]
            if redundant:
                out = [c for c in out if c not in redundant]
                log.append({"rule": "DM_UNSPEC_REDUNDANT", "citation": "OGCR I.C.4.a", "from": [r.code for r in redundant], "to": None})

    # --- Type 1 diabetes is not reported with long-term insulin use ---
    if any(c.code.startswith("E10") for c in out):
        z794 = [c for c in out if c.code == "Z79.4"]
        if z794:
            out = [c for c in out if c not in z794]
            log.append({"rule": "T1DM_NO_Z794", "citation": "OGCR I.C.4.a.3", "from": ["Z79.4"], "to": None})

    # --- Unspecified code next to a specific code of the same category (not injuries) ---
    cats = {}
    for c in out:
        cats.setdefault(_cat(c.code), []).append(c)
    for cat, group in cats.items():
        if len(group) > 1 and cat[0] not in "ST":
            unspec = [c for c in group if "unspecified" in kb.describe(c.code).lower()]
            specific = [c for c in group if c not in unspec]
            if unspec and specific:
                for u in unspec:
                    specific[0].finding_ids = sorted(set(specific[0].finding_ids) | set(u.finding_ids))
                out = [c for c in out if c not in unspec]
                log.append({"rule": "UNSPEC_SIBLING_REDUNDANT", "citation": "OGCR I.B.2",
                            "from": [u.code for u in unspec], "to": specific[0].code})

    # --- One code per code: merge duplicates ---
    seen = {}
    for c in out:
        if c.code in seen:
            seen[c.code].finding_ids = sorted(set(seen[c.code].finding_ids) | set(c.finding_ids))
            seen[c.code].decisiveness = max(seen[c.code].decisiveness, c.decisiveness)
        else:
            seen[c.code] = c
    return list(seen.values()), log


def check(choices: list[CodeChoice], findings: dict[str, Finding], note_text: str, setting: str,
          kb: ICD10KB) -> list[Issue]:
    issues: list[Issue] = []
    codes = [c.code for c in choices]
    definitive = [c for c in codes if not c.startswith(DEFINITIVE_EXCLUDE_PREFIX)
                  and not kb.describe(c).lower().startswith("pain in")]

    for ch in choices:
        c = ch.code
        fs = [findings[f] for f in ch.finding_ids if f in findings]
        # 1. Billable / valid
        if not kb.valid(c):
            issues.append(Issue(c, "INVALID_CODE", "block", f"{c} is not in ICD-10-CM", "Tabular list",
                                {"action": "renavigate"}))
            continue
        if not kb.is_billable(c):
            issues.append(Issue(c, "NOT_BILLABLE", "block", f"{c} is a header; a more specific code is required",
                                "OGCR I.B.2 (level of detail)", {"action": "renavigate"}))
        # 2. Evidence grounding: every code must point at text that is really in the note
        if not fs:
            issues.append(Issue(c, "UNGROUNDED", "block", "no evidence span supports this code", "audit policy",
                                {"action": "drop"}))
            continue
        for f in fs:
            if note_text[f.start:f.end].lower() != f.quote.lower():
                issues.append(Issue(c, "UNGROUNDED", "block", f"quote '{f.quote}' not found at its span",
                                    "audit policy", {"action": "drop"}))
        asserts = {f.assertion for f in fs}
        # 3. Assertion status
        if asserts == {"negated"}:
            issues.append(Issue(c, "NEGATED", "block", "condition is documented as absent", "OGCR I.B.x / documentation",
                                {"action": "drop"}))
        if "family" in asserts and not c.startswith(("Z80", "Z81", "Z82", "Z83", "Z84")):
            issues.append(Issue(c, "FAMILY_NOT_PATIENT", "block", "family history must use Z80-Z84",
                                "OGCR I.C.21.c.4", {"action": "renavigate", "hint": "family history of"}))
        if "historical" in asserts and asserts <= {"historical"} and not c.startswith(("Z85", "Z86", "Z87", "Z92")):
            issues.append(Issue(c, "HISTORY_NOT_CURRENT", "block", "resolved/past condition must use a history Z code",
                                "OGCR I.C.21.c.4", {"action": "renavigate", "hint": "personal history of"}))
        if asserts == {"uncertain"}:
            if setting in ("outpatient", "ed"):
                issues.append(Issue(c, "UNCERTAIN_OUTPATIENT", "block",
                                    "uncertain diagnosis ('rule out', 'probable') is not coded in outpatient/ED; code the symptoms",
                                    "OGCR IV.H", {"action": "drop"}))
            else:
                issues.append(Issue(c, "UNCERTAIN_INPATIENT", "info", "coded as if established at discharge",
                                    "OGCR II.H"))
        # 4. Laterality and 7th character against the evidence
        desc = kb.describe(c).lower()
        lats = {f.laterality for f in fs if f.laterality}
        if lats:
            if ("right" in desc and "right" not in lats) or ("left" in desc and "left" not in lats):
                issues.append(Issue(c, "LATERALITY_MISMATCH", "block", f"note says {sorted(lats)}, code says otherwise",
                                    "OGCR I.B.13", {"action": "renavigate"}))
            elif "right" not in desc and "left" not in desc and _has_sided_siblings(kb, c):
                issues.append(Issue(c, "LATERALITY_UNSPECIFIED", "warn", "side is documented but code is unspecified side",
                                    "OGCR I.B.13", {"action": "renavigate"}))
        encs = {f.encounter for f in fs if f.encounter}
        if c[0] in "ST" and len(c.replace(".", "")) == 7 and encs:
            seventh = c[-1]
            want = {"initial": "A", "subsequent": "D", "sequela": "S"}
            if not any(seventh == want[e] or (e == "initial" and seventh in "ABC") for e in encs):
                issues.append(Issue(c, "SEVENTH_CHAR_MISMATCH", "block", f"7th character {seventh} vs documented {sorted(encs)}",
                                    "OGCR I.C.19.a", {"action": "renavigate"}))

    # 5. Signs/symptoms integral to a confirmed diagnosis
    for ch in choices:
        c = ch.code
        if not (c.startswith("R") or kb.describe(c).lower().startswith("pain in")):
            continue
        hits = [d for d in definitive if any(d.startswith(k) and _cat(c)[:3] in v for k, v in INTEGRAL.items())]
        if hits:
            issues.append(Issue(c, "SYMPTOM_INTEGRAL", "block", f"routinely part of {', '.join(hits)}",
                                "OGCR I.B.5", {"action": "drop"}))
        elif definitive:
            issues.append(Issue(c, "SYMPTOM_MAYBE_INTEGRAL", "warn",
                                f"symptom coded alongside definitive diagnoses {definitive}; confirm it is not integral",
                                "OGCR I.B.5-6"))

    # 6. Excludes1 conflicts between codes in the same set
    for a in codes:
        for b in codes:
            if a == b:
                continue
            for src, note, refs in kb.excludes1(a):
                if any(r.matches(b) for r in refs):
                    issues.append(Issue(a, "EXCLUDES1", "block", f"{a} Excludes1 {b} ({note.strip()})",
                                        f"OGCR I.A.12.a; tabular note at {src}", {"action": "resolve_pair", "other": b}))
                    break

    # 7. Redundant hierarchy: a code and its own ancestor/descendant both present
    for a in codes:
        for b in codes:
            if a != b and b.replace(".", "").startswith(a.replace(".", "")):
                issues.append(Issue(a, "REDUNDANT_PARENT", "block", f"{a} is less specific than {b}", "OGCR I.B.2",
                                    {"action": "drop"}))

    # 8. 'Use additional code' notes: informational pairing hints
    for c in codes:
        for src, note, refs in kb.use_additional(c):
            if not ("." in src or len(src) == 3) or "-" in src:
                continue  # chapter/block-wide notes (e.g. tobacco) are too generic to flag per code
            if refs and not any(r.matches(o) for r in refs for o in codes if o != c):
                issues.append(Issue(c, "USE_ADDITIONAL_HINT", "info",
                                    f"tabular asks for an additional code: {note.strip().splitlines()[0]}",
                                    f"OGCR I.A.13; tabular note at {src}"))
    return issues


def sequence(choices: list[CodeChoice], findings: dict[str, Finding], kb: ICD10KB) -> list[CodeChoice]:
    """First-listed/principal ordering.
    1. assessment-section definitive diagnoses (in the order the assessment lists them), then other
       diagnoses, then symptoms, then status/history Z codes, then external causes;
    2. tabular pairing notes: a 'use additional code' source goes before the code it asks for
       (I13.0 before I50.23, N39.0 before B96.20); a 'code first' target goes before the code that names it."""
    def pos(ch, assessment_only):
        fs = [findings[f] for f in (ch.anchor_ids or ch.finding_ids) if f in findings]
        if assessment_only:
            fs = [f for f in fs if f.in_assessment] or fs
        return min((f.start for f in fs), default=10**9)

    def bucket(ch):
        c = ch.code
        in_ap = any(findings[f].in_assessment for f in ch.finding_ids if f in findings)
        if c[0] in "VWXY":
            return 4
        if c[0] == "Z":
            return 3
        if c[0] == "R":
            return 2 if not in_ap else 1
        return 0 if in_ap else 1

    ordered = sorted(choices, key=lambda ch: (bucket(ch), pos(ch, bucket(ch) == 0), ch.code))
    for _ in range(20):
        codes = [c.code for c in ordered]
        move = None
        for i, ch in enumerate(ordered):
            # 'code first X' on ch: X must precede ch
            for _, _, refs in kb.code_first(ch.code):
                j = next((j for j, o in enumerate(codes) if j > i and any(r.matches(o) for r in refs)), None)
                if j is not None:
                    move = (j, i)
                    break
            if move:
                break
            # 'use additional code Y' on ch: ch must precede Y
            for src, _, refs in kb.use_additional(ch.code):
                if "-" in src or not refs:
                    continue
                j = next((j for j, o in enumerate(codes) if j < i and o != ch.code and any(r.matches(o) for r in refs)), None)
                if j is not None:
                    move = (i, j)
                    break
            if move:
                break
        if not move:
            break
        frm, to = move
        ordered.insert(to, ordered.pop(frm))
    return ordered
