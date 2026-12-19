"""Evidence Critic (LLM) - targeted, not a debate.

Only codes that the deterministic checks could not settle (warnings, low decisiveness) are sent here,
each with its own evidence clause and the specific concern. One focused question per code replaces
N full Actor<->Critic rounds over the whole chart.
"""
from __future__ import annotations

from ..kb import ICD10KB
from ..llm import BaseLLM, Budget
from ..schemas import CodeChoice, Finding, Issue
from .. import text as T

SYSTEM = """You are the Evidence Critic on an ICD-10-CM coding team. For each proposed code you get the
exact evidence from the note and a specific concern raised by the rule checker. Decide:
- "support": the evidence documents this exact code (and the concern does not apply),
- "reject": the code should not be reported (say which guideline idea applies),
- "more_specific": a more specific code is documented; give a short search hint.
Judge only from the note text shown. JSON shape:
{"reviews": [{"code": str, "verdict": "support"|"reject"|"more_specific", "reason": str, "hint": str|null}]}"""


class EvidenceCritic:
    name = "evidence_critic"

    def __init__(self, llm: BaseLLM, kb: ICD10KB):
        self.llm, self.kb = llm, kb

    def run(self, items: list[tuple[CodeChoice, list[Issue]]], findings: dict[str, Finding], note_text: str,
            budget: Budget, audit) -> dict[str, dict]:
        if not items:
            return {}
        if self.llm.offline:
            audit.log(self.name, "skipped", mode="offline", n=len(items),
                      note="offline mode has no semantic critic; these codes stay in review")
            return {}
        blocks = []
        for ch, iss in items:
            ev = []
            for fid in ch.finding_ids:
                f = findings.get(fid)
                if f:
                    s, e = T.sentence_bounds(note_text, f.start)
                    ev.append(note_text[s:e].strip())
            concerns = "; ".join(f"{i.rule_id}: {i.message}" for i in iss) or f"low navigator confidence ({ch.decisiveness})"
            blocks.append(f"CODE {ch.code} = {self.kb.full_text(ch.code)}\nEVIDENCE: {' | '.join(ev)}\nCONCERN: {concerns}")
        data, usage = self.llm.complete_json(SYSTEM, "\n\n".join(blocks), budget=budget, effort="high")
        out = {r.get("code"): r for r in data.get("reviews", []) if r.get("code")}
        audit.log(self.name, "review", mode=self.llm.name, n=len(items), verdicts=out, usage=usage.__dict__)
        return out
