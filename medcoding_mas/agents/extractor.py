"""Evidence Extractor agent.

Finds every codeable statement and *grounds* it to an exact span of the note.
Anything the model "finds" that cannot be located in the note is dropped
(hallucination guard). A deterministic NegEx-style pass gives a second opinion
on assertion status; disagreements are kept as a signal for the Arbiter.
"""
from __future__ import annotations

import json
import os
import re

from ..kb import ICD10KB, expand_abbrev, tokenize
from ..prompts import BASE_PROMPTS, get_prompt, prompt_source
from ..llm import BaseLLM, Budget
from ..schemas import Finding, Note
from .. import text as T

SYSTEM = BASE_PROMPTS["extractor"]   # base prompt; at run time get_prompt() may return a tuned one

# words that only modify a neighbouring condition ("right lower lobe", "stable", "recurrent")
MODIFIER_TOKENS = set("""right left bilateral lower upper middle lobe lobes stable mild moderate severe acute chronic
initial encounter subsequent closed open intermittent persistent recurrent single episode currently now well
controlled uncontrolled improving worsening new old normal unremarkable distal proximal side""".split())
# care-process words: a phrase made only of these is workflow, not a diagnosis ("routine follow-up", "discharge home")
WORKFLOW_TOKENS = set("""routine follow up visit recheck continue plan discharge discharged home daily twice mg
months weeks days week month day hours consult admit admitted return clinic office here today tomorrow
check screening test tests results pending order ordered start started stop iv oral dose exam examination
hpi history present illness chief complaint medications imaging labs""".split())


def _index_entries():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "index_seed.json")
    with open(path) as f:
        return json.load(f)["entries"]


INDEX = _index_entries()


def index_lookup(concept: str) -> list[tuple[str, str, int]]:
    """Alphabetic-index style lookup: entries whose every token appears in the concept, longest first."""
    toks = set(tokenize(expand_abbrev(concept)))
    hits = []
    for e in INDEX:
        et = tokenize(expand_abbrev(e["term"]))
        if et and all(t in toks for t in et):
            hits.append((e["term"], e["code"], len(et)))
    return sorted(hits, key=lambda h: -h[2])


class EvidenceExtractor:
    name = "evidence_extractor"

    def __init__(self, llm: BaseLLM, kb: ICD10KB):
        self.llm, self.kb = llm, kb

    def run(self, note: Note, budget: Budget, audit) -> list[Finding]:
        if self.llm.offline:
            findings = self._heuristic(note)
            audit.log(self.name, "extract", mode="offline-heuristic", n=len(findings))
        else:
            findings = self._llm(note, budget, audit)
        return findings

    # ---------------- LLM path ----------------
    @staticmethod
    def user_message(note: Note) -> str:
        return f"Setting: {note.setting}\n\nNOTE:\n{note.text}"

    @staticmethod
    def parse_findings(note: Note, data: dict) -> tuple[list[Finding], list[str]]:
        """Turn the model's JSON into grounded Findings. Quotes not found in the note are dropped."""
        out, dropped = [], []
        hint = 0
        for i, item in enumerate(data.get("findings", []) if isinstance(data, dict) else []):
            if not isinstance(item, dict):
                continue
            q = (item.get("quote") or "").strip()
            span = T.ground(note.text, q, hint)
            if not span:
                dropped.append(q)
                continue
            s, e = span
            hint = s
            det = T.assertion(note.text, s, e)
            llm_assert = (item.get("assertion") or "present").lower()
            sec = T.section_at(note.text, s)
            f = Finding(fid=f"F{i+1}", quote=note.text[s:e], start=s, end=e,
                        concept=item.get("concept") or q, assertion=llm_assert, section=sec,
                        laterality=item.get("laterality"), encounter=item.get("encounter"),
                        attributes=list(item.get("attributes") or []),
                        in_assessment=bool(item.get("in_assessment")) or sec in T.ASSESSMENT_SECTIONS)
            if det != llm_assert:
                f.attributes.append(f"assertion_disagreement:{det}")
            out.append(f)
        return out, dropped

    def _llm(self, note: Note, budget: Budget, audit) -> list[Finding]:
        data, usage = self.llm.complete_json(get_prompt("extractor"), self.user_message(note), budget=budget,
                                             effort="medium")
        out, dropped = self.parse_findings(note, data)
        audit.log(self.name, "extract", mode=self.llm.name, n=len(out), ungrounded_dropped=dropped,
                  usage=usage.__dict__, prompt=prompt_source("extractor"))
        return out

    # ---------------- offline heuristic path ----------------
    def _heuristic(self, note: Note) -> list[Finding]:
        text = note.text
        findings: list[Finding] = []
        last_by_clause: dict[int, Finding] = {}
        for chunk, s, e in T.chunk_mentions(text):
            if text[e:e + 1] == ":":
                continue                      # a section header, not a mention
            toks = tokenize(expand_abbrev(chunk))
            cs, _ = T.sentence_bounds(text, s)
            if not toks:
                continue
            # pure modifiers attach to the previous finding in the same clause
            if all(t in MODIFIER_TOKENS or t.isdigit() for t in toks):
                prev = last_by_clause.get(cs)
                if prev:
                    prev.attributes.append(chunk.lower())
                    prev.concept += " " + chunk.lower()
                    a = T.attributes(chunk)
                    prev.laterality = prev.laterality or a["laterality"]
                    prev.encounter = prev.encounter or a["encounter"]
                continue
            idx = index_lookup(chunk)
            content = [t for t in toks if t not in MODIFIER_TOKENS and t not in WORKFLOW_TOKENS and not t.isdigit()]
            if not content:
                continue
            top = self.kb.search(chunk, k=3)
            ok = bool(idx) or (top and top[0][1] >= 12 and self.kb.coverage(" ".join(content), top[0][0]) >= 0.8)
            if not ok:
                continue
            ce = text.find("\n", e)
            window = text[s: ce if ce != -1 else len(text)]
            a = T.attributes(re.split(r"(?<!E)[.;]", window)[0])
            sec = T.section_at(text, s)
            # one phrase can hold two codeable concepts from different chapters
            # ("UTI due to E. coli", "type 1 diabetes on an insulin pump"): split them
            entries = [h for h in idx if not any(set(tokenize(h[0])) < set(tokenize(o[0])) for o in idx)]
            groups = {}
            for term, code, n in entries:
                groups.setdefault(code[0], []).append(term)
            concepts = [chunk.lower()] if len(groups) <= 1 else [max(g, key=len) for g in groups.values()]
            if len(groups) <= 1:
                # drop care-process words from the search phrase ("hypertension here for routine follow-up")
                concepts = [" ".join(w for w in chunk.lower().split()
                                     if not re.fullmatch(r"\d{2,}[\d.,/]*", w)
                                     and (not set(tokenize(w)) or not set(tokenize(w)) <= WORKFLOW_TOKENS))]
            for concept in concepts:
                f = Finding(fid=f"F{len(findings)+1}", quote=chunk, start=s, end=e, concept=concept,
                            assertion=T.assertion(text, s, e), section=sec, laterality=a["laterality"],
                            encounter=a["encounter"], attributes=list(a["attributes"]),
                            in_assessment=sec in T.ASSESSMENT_SECTIONS)
                findings.append(f)
                last_by_clause[cs] = f
        # ED / urgent care injury notes: episode of care defaults to initial when treated actively
        if note.setting == "ed":
            for f in findings:
                if f.encounter is None and re.search(r"fracture|sprain|injur|fall|laceration", f.concept):
                    f.encounter = "initial"
        return findings
