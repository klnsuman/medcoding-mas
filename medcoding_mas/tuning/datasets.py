"""Per-agent training examples built from charts with gold codes.

Each example's `task_input` is the exact user message the agent sends at run time, so GEPA scores the prompt
on the real message format. Labels:

  extractor  -> the chart's gold codes (scored end to end: findings -> offline navigator + guideline engine)
  navigator  -> one gold code per finding (or the component code a guideline rule combines into a gold code,
                e.g. I10 for a hypertension finding when the gold set has I12.9)
  critic     -> per proposed code: "support" if it is in the gold set, else "reject"

Multi-document charts are flattened into one text for tuning (gold codes are per chart, not per document).
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

from ..agents.critic import EvidenceCritic
from ..agents.extractor import EvidenceExtractor
from ..kb import ICD10KB, get_kb
from ..llm import MockLLM
from ..orchestrator import CodingTeam, load_note
from ..schemas import Note


@dataclass
class Example:
    """Framework-free example; `to_dspy()` converts it for the optimiser."""
    agent: str
    task_input: str
    note_id: str
    label: dict = field(default_factory=dict)

    def to_dspy(self):
        import dspy
        return dspy.Example(task_input=self.task_input, note_id=self.note_id, **self.label).with_inputs("task_input")


def load_notes(dirs: list[str]) -> list[Note]:
    notes = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            n = load_note(p, flatten=True)
            if n.gold_codes:
                notes.append(n)
    return notes


def offline_state(note: Note, team: CodingTeam | None = None) -> dict:
    """Run the offline pipeline up to the guideline checks, keeping the intermediate state
    (findings, the navigator's own choices before combination, the combination log, the issues)."""
    team = team or CodingTeam(llm=MockLLM())
    s = team._start(note)
    s.update(team.n_extract(s))
    s.update(team.n_prior(s))
    s.update(team.n_plan(s))
    s.update(team.n_navigate(s))
    s["nav_choices"] = {fid: c.code for c in s["choices"] for fid in c.finding_ids}
    s.update(team.n_assemble(s))
    s.update(team.n_verify(s))
    return s


def extractor_examples(notes: list[Note]) -> list[Example]:
    return [Example("extractor", EvidenceExtractor.user_message(n), n.note_id, {"gold_codes": sorted(n.gold_codes)})
            for n in notes]


def navigator_examples(notes: list[Note], kb: ICD10KB | None = None) -> list[Example]:
    kb = kb or get_kb()
    team = CodingTeam(llm=MockLLM(), kb=kb)
    out = []
    for n in notes:
        s = offline_state(n, team)
        gold = set(n.gold_codes)
        acceptable = set(gold)                      # gold codes, plus parts that a guideline rule combines into one
        for entry in s.get("combine_log", []):
            if entry.get("to") in gold:
                acceptable |= set(entry.get("from") or [])
        for f in s["findings"].values():
            if f.assertion == "negated" or (f.assertion == "uncertain" and n.setting in ("outpatient", "ed")):
                continue
            user, options, _ = team.navigator.flat_view(f, n.setting)
            chosen = s["nav_choices"].get(f.fid)
            if chosen in acceptable and chosen in options:
                label = chosen
            else:
                hits = [c for c in options if c in acceptable]
                if len(hits) != 1:
                    continue                        # no unambiguous label for this finding: leave it out
                label = hits[0]
            out.append(Example("navigator", user, n.note_id,
                               {"gold_code": label, "options": options, "finding": f.quote}))
    return out


def critic_examples(notes: list[Note], kb: ICD10KB | None = None) -> list[Example]:
    kb = kb or get_kb()
    team = CodingTeam(llm=MockLLM(), kb=kb)
    critic = EvidenceCritic(MockLLM(), kb)
    out = []
    for n in notes:
        s = offline_state(n, team)
        gold = set(n.gold_codes)
        by_code = {}
        for i in s["issues"]:
            by_code.setdefault(i.code, []).append(i)
        for ch in s["choices"]:
            user = critic.user_message([(ch, by_code.get(ch.code, []))], s["findings"], s["note"].text)
            out.append(Example("critic", user, n.note_id,
                               {"code": ch.code, "gold_verdict": "support" if ch.code in gold else "reject"}))
    return out


BUILDERS = {"extractor": extractor_examples, "navigator": navigator_examples, "critic": critic_examples}


def build(agent: str, notes: list[Note]) -> list[Example]:
    return BUILDERS[agent](notes)


def summary(examples: list[Example]) -> dict:
    d = {"n": len(examples)}
    if examples and examples[0].agent == "critic":
        d["reject"] = sum(e.label["gold_verdict"] == "reject" for e in examples)
    return d


def dump(examples: list[Example], path: str):
    with open(path, "w") as f:
        for e in examples:
            f.write(json.dumps(e.__dict__) + "\n")
