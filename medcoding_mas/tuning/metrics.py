"""Scores and written feedback for each agent's output. GEPA reads the feedback text when it rewrites a
prompt, so the feedback says *what* was wrong in coding terms (missed code, wrong child, ungrounded quote),
never just a number.

Aggregates are micro P/R/F1:
  extractor  codes reached end to end (accepted + review) vs the chart's gold codes
  navigator  chosen leaf vs the labelled leaf (NONE = miss; a wrong or out-of-list code = false positive + miss)
  critic     the 'reject' decision: catching proposed codes that are not in the gold set
"""
from __future__ import annotations

from dataclasses import dataclass

from ..kb import ICD10KB, get_kb
from ..llm import MockLLM, parse_json
from ..orchestrator import CodingTeam
from ..schemas import Note


@dataclass
class Scored:
    score: float
    feedback: str
    tp: int = 0
    fp: int = 0
    fn: int = 0


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


class Scorer:
    def __init__(self, notes: list[Note], kb: ICD10KB | None = None):
        self.kb = kb or get_kb()
        self.notes = {n.note_id: n for n in notes}

    def _desc(self, code: str) -> str:
        return f"{code} ({self.kb.describe(code)})" if self.kb.valid(code) else code

    # ------------------------------------------------------------------ extractor
    def codes_from_output(self, note: Note, output: str) -> tuple[set[str], list[str], str | None]:
        from ..agents.extractor import EvidenceExtractor
        try:
            data = parse_json(output)
        except ValueError:
            return set(), [], "The reply was not valid JSON with a 'findings' list."
        findings, dropped = EvidenceExtractor.parse_findings(note, data)
        team = CodingTeam(llm=MockLLM(), kb=self.kb)          # fresh team per call: safe under parallel scoring
        team.extractor.run = lambda _note, _budget, _audit: findings
        res, _ = team.run(note)
        return set(res["final_codes"]) | set(res["review_codes"]), dropped, None

    def extractor(self, label: dict, note_id: str, output: str) -> Scored:
        note = self.notes[note_id]
        gold = set(label["gold_codes"])
        got, dropped, err = self.codes_from_output(note, output)
        if err:
            return Scored(0.0, err, 0, 0, len(gold))
        tp, fp, fn = len(got & gold), len(got - gold), len(gold - got)
        _, _, f1 = prf(tp, fp, fn)
        fb = []
        if gold - got:
            fb.append("Missed (no finding led to these codes): " + "; ".join(self._desc(c) for c in sorted(gold - got)))
        if got - gold:
            fb.append("Extra codes from findings that should not be coded or were too broad: "
                      + "; ".join(self._desc(c) for c in sorted(got - gold)))
        if dropped:
            fb.append(f"Quotes not found verbatim in the note were discarded: {dropped}")
        return Scored(f1, " ".join(fb) or "All gold codes reached, nothing extra.", tp, fp, fn)

    # ------------------------------------------------------------------ navigator
    def navigator(self, label: dict, note_id: str, output: str) -> Scored:
        gold, options = label["gold_code"], label["options"]
        try:
            code = (parse_json(output).get("code") or "").strip()
        except ValueError:
            return Scored(0.0, "The reply was not valid JSON with a 'code' field.", 0, 0, 1)
        if code == "NONE" or not code:
            return Scored(0.0, f"Answered NONE, but the evidence supports {self._desc(gold)}.", 0, 0, 1)
        if code not in options:
            return Scored(0.0, f"Answered {code}, which is not in the candidate list; only listed codes are allowed. "
                               f"Correct: {self._desc(gold)}.", 0, 1, 1)
        if code == gold:
            return Scored(1.0, f"Correct: {self._desc(gold)}.", 1, 0, 0)
        same_cat = self.kb.category(code) == self.kb.category(gold)
        why = ("right category, wrong level of detail" if same_cat else "wrong category")
        return Scored(0.3 if same_cat else 0.0,
                      f"Chose {self._desc(code)}; correct is {self._desc(gold)} ({why}). "
                      f"Finding was {label.get('finding')!r}.", 0, 1, 1)

    # ------------------------------------------------------------------ critic
    def critic(self, label: dict, note_id: str, output: str) -> Scored:
        code, want = label["code"], label["gold_verdict"]
        try:
            reviews = parse_json(output).get("reviews") or []
        except ValueError:
            return Scored(0.0, "The reply was not valid JSON with a 'reviews' list.", 0, 0, int(want == "reject"))
        r = next((x for x in reviews if isinstance(x, dict) and x.get("code") == code),
                 reviews[0] if reviews and isinstance(reviews[0], dict) else {})
        verdict = (r.get("verdict") or "").lower()
        said_reject = verdict in ("reject", "more_specific")
        gold_reject = want == "reject"
        tp, fp, fn = int(said_reject and gold_reject), int(said_reject and not gold_reject), int(gold_reject and not said_reject)
        ok = said_reject == gold_reject
        if ok:
            fb = f"Correct verdict for {self._desc(code)}."
        elif gold_reject:
            fb = (f"Supported {self._desc(code)}, but it is not reportable for this chart "
                  f"(not documented, integral to another diagnosis, or wrong specificity). Reason given: {r.get('reason')!r}.")
        else:
            fb = f"Rejected {self._desc(code)}, but the evidence documents it and it belongs on the claim. Reason given: {r.get('reason')!r}."
        return Scored(1.0 if ok else 0.0, fb, tp, fp, fn)

    def score(self, agent: str, label: dict, note_id: str, output: str) -> Scored:
        return getattr(self, agent)(label, note_id, output)
