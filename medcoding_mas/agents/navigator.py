"""Hierarchy Navigator agent (one worker per finding, run in parallel).

Mirrors how human coders work: Alphabetic Index -> Tabular list -> descend to a billable leaf.
  1. candidate entry points: index-style lookup + BM25 over descriptions/inclusion terms
  2. closed-world choice: the model may only pick from codes that exist in the tabular list,
     so an invented or non-billable code is impossible by construction
  3. small subtrees (<= SUBTREE_MAX leaves) are shown flat in ONE call; big ones are descended
     level by level (each level is a short, cheap call). That keeps cost proportional to ambiguity.
  4. if the note does not support a more specific child, the 'unspecified' child is chosen and
     flagged (used_default) so the Arbiter can lower confidence instead of guessing.
"""
from __future__ import annotations

import re

from ..kb import DEFAULT_TOKENS, ICD10KB, expand_abbrev, tokenize
from ..prompts import BASE_PROMPTS, get_prompt, prompt_source
from ..llm import BaseLLM, Budget
from ..schemas import CodeChoice, Finding
from .extractor import index_lookup

SUBTREE_MAX = 40

SYSTEM = BASE_PROMPTS["navigator"]   # base prompt; at run time get_prompt() may return a tuned one


class HierarchyNavigator:
    name = "hierarchy_navigator"

    def __init__(self, llm: BaseLLM, kb: ICD10KB):
        self.llm, self.kb = llm, kb

    # ---------- query & candidates ----------
    def query_for(self, f: Finding, hint: str | None = None) -> str:
        parts = [f.concept] + [a for a in f.attributes if not a.startswith("assertion_")]
        if f.laterality:
            parts.append(f.laterality)
        if f.encounter:
            parts.append(f"{f.encounter} encounter")
        if f.assertion == "family":
            parts.insert(0, "family history of")
        elif f.assertion == "historical":
            parts.insert(0, "personal history of")
        if hint:
            parts.insert(0, hint)
        return " ".join(parts)

    def candidates(self, f: Finding, query: str, exclude: set[str]) -> tuple[list[str], set[str], set[str]]:
        entry_nodes = [code for _, code, _ in index_lookup(query)]
        leaves, from_index = [], set()
        for node in entry_nodes:
            if self.kb.valid(node):
                ds = self.kb.leaf_descendants(node)
                if len(ds) <= 400:
                    leaves += ds
                    from_index |= set(ds)
        for code, _ in self.kb.search(query, k=25):
            if self.kb.is_billable(code):
                leaves.append(code)
            else:
                ds = self.kb.leaf_descendants(code)
                leaves += ds[:60]
        seen, out = set(), []
        for c in leaves:
            if c not in seen and c not in exclude and self.kb.is_billable(c):
                seen.add(c)
                out.append(c)
        return out, from_index, set(entry_nodes)

    def score(self, query: str, code: str, from_index: set[str], entry: set[str] = frozenset()) -> float:
        """Heuristic leaf score: evidence coverage minus unsupported specificity."""
        q = set(tokenize(expand_abbrev(query)))
        qw = sum(self.kb.idf(t) for t in q) or 1.0
        full = set(tokenize(self.kb.full_text(code)))
        own = set(tokenize(self.kb.describe(code)))
        cover = sum(self.kb.idf(t) for t in q if t in full) / qw
        unsupported = [t for t in own if t not in q and t not in DEFAULT_TOKENS]
        own_w = sum(self.kb.idf(t) for t in own) or 1.0
        penalty = 0.5 * sum(self.kb.idf(t) for t in unsupported) / own_w   # share of the code's own detail not in the note
        bonus = (0.35 if code in entry else 0.15 if code in from_index else 0.0)
        # 'with X' in the code vs 'without X' in the note (and the reverse) is a contradiction, not a near match
        ql, dl = expand_abbrev(query), self.kb.describe(code).lower()
        w_c, wo_c = set(re.findall(r"\bwith (\w+)", dl)), set(re.findall(r"\bwithout (\w+)", dl))
        w_q, wo_q = set(re.findall(r"\bwith (\w+)", ql)), set(re.findall(r"\bwithout (\w+)", ql))
        penalty += 0.3 * (len(w_c & wo_q) + len(wo_c & w_q))
        bonus += 0.03 * ("without" in own) + 0.02 * ("unspecified" in own)     # tabular default when nothing more is said
        return cover - penalty + bonus

    # ---------- main ----------
    def run(self, f: Finding, budget: Budget, audit, setting: str, hint: str | None = None,
            exclude: set[str] | None = None, extra: list[str] | None = None,
            extra_min: float = 0.0) -> CodeChoice | None:
        """`extra`: codes suggested by an upstream classifier prior. Only those with some evidence in this
        finding (score >= extra_min) join its closed candidate list, so a prior code meant for another finding
        does not widen every shortlist (which would also cost extra calls)."""
        exclude = exclude or set()
        query = self.query_for(f, hint)
        cands, from_index, entry = self.candidates(f, query, exclude)
        extra = [c for c in (extra or []) if c not in exclude and self.kb.is_billable(c)
                 and self.score(query, c, from_index, entry) >= extra_min]
        added = [c for c in extra if c not in cands]
        cands += added
        if not cands:
            audit.log(self.name, "no_candidates", finding=f.fid, query=query)
            return None
        ranked = sorted(((self.score(query, c, from_index, entry), c) for c in cands), key=lambda x: (-x[0], x[1]))
        if self.llm.offline:
            (s1, best), s2 = ranked[0], (ranked[1][0] if len(ranked) > 1 else 0.0)
            decisive = max(0.0, min(1.0, (s1 - s2) * 4 + (0.4 if s1 > 0.8 else 0.0)
                                    + (0.3 if best in entry else 0.0)))
            choice = self._choice(best, f, decisive, mode="offline-heuristic")
            planned = self.planned_calls(ranked, best, extra)
            budget.count_offline(planned)
            audit.log(self.name, "navigate", finding=f.fid, query=query, mode="offline-heuristic",
                      top=[(c, round(s, 3)) for s, c in ranked[:5]], chosen=best, prior_candidates=added,
                      llm_equiv_calls=planned)
            return choice
        return self._llm(f, query, ranked, budget, audit, setting, extra)

    def _shortlist(self, ranked, extra: list[str] | None) -> list[str]:
        short = [c for _, c in ranked[:SUBTREE_MAX]]
        ranked_codes = {c for _, c in ranked}
        for c in extra or []:          # prior codes always reach the model, even when they rank low lexically
            if c in ranked_codes and c not in short:
                short = short[:-1] + [c] if len(short) >= SUBTREE_MAX else short + [c]
        return short

    def planned_calls(self, ranked, best: str, extra: list[str] | None = None) -> int:
        """How many calls `_llm` makes for this shortlist if the model follows the path to `best`:
        1 for a flat list, else 1 for the category plus 1 per level until a list of <= SUBTREE_MAX leaves."""
        shortlist = self._shortlist(ranked, extra)
        if len({self.kb.category(c) for c in shortlist}) <= 6:
            return 1
        path = list(reversed(self.kb.ancestors(best))) + [best]
        node, n = self.kb.category(best), 1
        while not self.kb.is_billable(node):
            n += 1
            if len(self.kb.leaf_descendants(node)) <= SUBTREE_MAX or node not in path:
                break
            node = path[path.index(node) + 1]
        return n

    def _choice(self, code: str, f: Finding, decisive: float, mode: str, rationale: str = "") -> CodeChoice:
        desc = self.kb.describe(code)
        path = list(reversed(self.kb.ancestors(code))) + [code]
        used_default = bool(set(tokenize(desc)) & {"unspecified"})
        return CodeChoice(code=code, description=desc, finding_ids=[f.fid], path=path,
                          decisiveness=round(decisive, 3), used_default=used_default,
                          reasons=[r for r in (rationale, f"navigator:{mode}") if r])

    @staticmethod
    def evidence_text(f: Finding, setting: str) -> str:
        return (f"Finding: {f.quote!r} (assertion={f.assertion}, laterality={f.laterality}, "
                f"episode={f.encounter}, details={f.attributes})\nNormalised: {f.concept}\nSetting: {setting}")

    def flat_view(self, f: Finding, setting: str) -> tuple[str, list[str], list[tuple[float, str]]]:
        """The single-call (flat) prompt this finding would get: (user message, closed option list, ranking).
        Used by the GEPA tuner so it scores exactly the message format the agent sends."""
        query = self.query_for(f)
        cands, from_index, entry = self.candidates(f, query, set())
        ranked = sorted(((self.score(query, c, from_index, entry), c) for c in cands), key=lambda x: (-x[0], x[1]))
        options = self._shortlist(ranked, None)
        return f"{self.evidence_text(f, setting)}\n\nCandidates:\n{self._render(options)}", options, ranked

    def _render(self, codes: list[str]) -> str:
        return "\n".join(f"- {c}: {self.kb.full_text(c)}" for c in codes)

    def _llm(self, f: Finding, query: str, ranked, budget: Budget, audit, setting: str,
             extra: list[str] | None = None) -> CodeChoice | None:
        evidence = self.evidence_text(f, setting)
        shortlist = self._shortlist(ranked, extra)
        # If the shortlist spans one small subtree, show it flat; otherwise descend category -> leaf.
        cats = sorted({self.kb.category(c) for c in shortlist})
        if len(shortlist) <= SUBTREE_MAX and len(cats) <= 6:
            options = shortlist
            data, usage = self.llm.complete_json(get_prompt("navigator"), f"{evidence}\n\nCandidates:\n{self._render(options)}",
                                                 budget=budget, effort="low")
            steps = [("flat", len(options))]
        else:
            # level 1: choose a category, level 2+: choose a child until a leaf
            node_opts = cats[:15]
            data, usage = self.llm.complete_json(
                get_prompt("navigator"), f"{evidence}\n\nPick the best CATEGORY first (answer one of these codes):\n{self._render(node_opts)}",
                budget=budget, effort="low")
            node = data.get("code")
            steps = [("category", len(node_opts))]
            while node in node_opts and not self.kb.is_billable(node):
                kids = [k for k in self.kb.children(node) if self.kb.valid(k)]
                leaves = self.kb.leaf_descendants(node)
                node_opts = list(leaves) if len(leaves) <= SUBTREE_MAX else kids
                data, u2 = self.llm.complete_json(get_prompt("navigator"), f"{evidence}\n\nCandidates:\n{self._render(node_opts)}",
                                                  budget=budget, effort="low")
                usage.add(u2)
                steps.append(("descend", len(node_opts)))
                node = data.get("code")
            options = node_opts
        code = data.get("code")
        if code == "NONE":
            audit.log(self.name, "navigate", finding=f.fid, mode=self.llm.name, chosen=None, steps=steps,
                      usage=usage.__dict__)
            return None
        if code not in options or not self.kb.is_billable(code):
            # closed-world guard: model answered outside the list -> fall back to best heuristic leaf
            audit.log(self.name, "closed_world_violation", finding=f.fid, answered=code)
            code = ranked[0][1]
            data["confidence"] = 0.3
        choice = self._choice(code, f, float(data.get("confidence") or 0.5), mode=self.llm.name,
                              rationale=data.get("rationale", ""))
        if data.get("missing_detail"):
            choice.reasons.append(f"missing detail: {data['missing_detail']}")
        audit.log(self.name, "navigate", finding=f.fid, query=query, mode=self.llm.name, chosen=code,
                  steps=steps, usage=usage.__dict__, prompt=prompt_source("navigator"))
        return choice
