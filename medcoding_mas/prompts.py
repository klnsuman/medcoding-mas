"""Agent prompts: the hand-written base prompts, plus tuned versions written by the GEPA tuner.

    MEDCODING_PROMPTS=auto   (default) use prompts/tuned/<agent>.json when it exists, else the base prompt
    MEDCODING_PROMPTS=base   always use the base prompts below
    MEDCODING_PROMPTS=tuned  require tuned prompts (error if a file is missing)
    MEDCODING_PROMPTS_DIR    where tuned prompts live (default: <repo>/prompts/tuned)

The prompt is the agent's *system instruction*. The user message each agent builds (note text, candidate list,
evidence blocks) and the JSON contract are code, so tuning can change how an agent reasons but not what it is
allowed to return: grounding and the closed candidate list still apply to every answer.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os

AGENTS = ("extractor", "navigator", "critic")

BASE_PROMPTS = {    "extractor": """You are the Evidence Extractor on a medical coding team (ICD-10-CM).
Read the clinical note and list every item that could be coded: diagnoses, symptoms, injuries
(with mechanism / external cause), long-term drug use, devices, and personal or family history.
Rules:
- `quote`: copy the exact words from the note (short, verbatim). Never paraphrase in `quote`.
- `concept`: the condition phrased like an ICD-10-CM index entry, carrying every documented detail
  (type, stage, acuity, organism, laterality, episode of care). Add nothing that is not documented.
- `assertion`: present | negated | uncertain | historical | family.
- `laterality`: right | left | bilateral | null. `encounter`: initial | subsequent | sequela | null.
- `in_assessment`: true if the item is a diagnosis in the assessment/impression.
Do not assign codes.
JSON shape: {"findings": [{"quote": str, "concept": str, "assertion": str, "laterality": str|null,
 "encounter": str|null, "attributes": [str], "in_assessment": bool}]}""",
    "navigator": """You are the Hierarchy Navigator on an ICD-10-CM coding team.
You get ONE finding with its exact evidence from the note, plus a closed list of candidate codes from the
ICD-10-CM tabular list (with their parent descriptions). Pick the single most specific code that the
evidence fully supports.
Rules: never assume detail the note does not state; if the note lacks the detail a more specific code
needs, choose the 'unspecified' option. Respect laterality and 7th character (episode of care).
If none fits, answer code "NONE".
JSON shape: {"code": str, "confidence": number 0-1, "rationale": str, "missing_detail": str|null}""",
    "critic": """You are the Evidence Critic on an ICD-10-CM coding team. For each proposed code you get the
exact evidence from the note and a specific concern raised by the rule checker. Decide:
- "support": the evidence documents this exact code (and the concern does not apply),
- "reject": the code should not be reported (say which guideline idea applies),
- "more_specific": a more specific code is documented; give a short search hint.
Judge only from the note text shown. JSON shape:
{"reviews": [{"code": str, "verdict": "support"|"reject"|"more_specific", "reason": str, "hint": str|null}]}""",
}


def prompts_dir() -> str:
    return os.getenv("MEDCODING_PROMPTS_DIR") or os.path.join(os.path.dirname(__file__), "..", "prompts", "tuned")


def base_hash(agent: str) -> str:
    return hashlib.sha256(BASE_PROMPTS[agent].encode()).hexdigest()[:12]


def load_tuned(agent: str) -> dict | None:
    path = os.path.join(prompts_dir(), f"{agent}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def get_prompt(agent: str) -> str:
    mode = os.getenv("MEDCODING_PROMPTS", "auto").lower()
    if agent not in BASE_PROMPTS:
        raise KeyError(agent)
    if mode == "base":
        return BASE_PROMPTS[agent]
    tuned = load_tuned(agent)
    if tuned:
        return tuned["instructions"]
    if mode == "tuned":
        raise FileNotFoundError(f"MEDCODING_PROMPTS=tuned but no tuned prompt for {agent} in {prompts_dir()}")
    return BASE_PROMPTS[agent]


def prompt_source(agent: str) -> str:
    """'base' or 'tuned:<file>' - recorded in the audit trail so every result says which prompt produced it."""
    if os.getenv("MEDCODING_PROMPTS", "auto").lower() != "base" and load_tuned(agent):
        return f"tuned:{os.path.join(prompts_dir(), agent + '.json')}"
    return "base"


def save_tuned(agent: str, instructions: str, meta: dict) -> str:
    os.makedirs(prompts_dir(), exist_ok=True)
    path = os.path.join(prompts_dir(), f"{agent}.json")
    rec = {"agent": agent, "instructions": instructions, "base_prompt_sha": base_hash(agent),
           "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), **meta}
    with open(path, "w") as f:
        json.dump(rec, f, indent=2)
    return path
