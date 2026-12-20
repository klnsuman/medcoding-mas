"""Evidence Critic (LLM) - targeted, not a debate.

Only codes that the deterministic checks could not settle (warnings, low decisiveness) are sent here,
each with its own evidence clause and the specific concern. One focused question per code replaces
N full Actor<->Critic rounds over the whole chart.
"""
from __future__ import annotations

from ..kb import ICD10KB
from ..prompts import BASE_PROMPTS, get_prompt, prompt_source
from ..llm import BaseLLM, Budget
from ..schemas import CodeChoice, Finding, Issue
from .. import text as T

SYSTEM = BASE_PROMPTS["critic"]   # base prompt; at run time get_prompt() may return a tuned one


class EvidenceCritic:
    name = "evidence_critic"

    def __init__(self, llm: BaseLLM, kb: ICD10KB):
        self.llm, self.kb = llm, kb

    def user_message(self, items: list[tuple[CodeChoice, list[Issue]]], findings: dict[str, Finding],
                     note_text: str) -> str:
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
        return "\n\n".join(blocks)

    def run(self, items: list[tuple[CodeChoice, list[Issue]]], findings: dict[str, Finding], note_text: str,
            budget: Budget, audit) -> dict[str, dict]:
        if not items:
            return {}
        if self.llm.offline:
            audit.log(self.name, "skipped", mode="offline", n=len(items),
                      note="offline mode has no semantic critic; these codes stay in review")
            return {}
        user = self.user_message(items, findings, note_text)
        data, usage = self.llm.complete_json(get_prompt("critic"), user, budget=budget, effort="high")
        out = {r.get("code"): r for r in data.get("reviews", []) if r.get("code")}
        audit.log(self.name, "review", mode=self.llm.name, n=len(items), verdicts=out, usage=usage.__dict__,
                  prompt=prompt_source("critic"))
        return out
