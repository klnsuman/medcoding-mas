"""Supervisor / orchestrator.

Graph (same node functions for both engines):

    extract -> plan -> navigate (parallel fan-out) -> assemble -> verify -> critique -> arbitrate
                         ^                                                                |
                         +---------------- repair (fixable blocks, max N rounds) ---------+
                                                                                           v
                                                                                       finalize

engine="python"    : a dependency-free runner (default)
engine="langgraph" : the same nodes compiled into a LangGraph StateGraph
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from . import guidelines as G
from .agents import Arbiter, ArbiterConfig, EvidenceCritic, EvidenceExtractor, HierarchyNavigator
from .audit import Audit
from .kb import ICD10KB, get_kb
from .llm import BaseLLM, Budget, BudgetExceeded, get_llm
from .schemas import CodeChoice, Note


class CaseState(TypedDict, total=False):
    note: Any
    findings: dict
    to_navigate: list
    choices: list
    rejected: list
    issues: list
    combine_log: list
    critic: dict
    round: int
    budget_exhausted: bool
    result: dict


class CodingTeam:
    def __init__(self, llm: BaseLLM | None = None, kb: ICD10KB | None = None, cfg: ArbiterConfig | None = None,
                 max_workers: int = 8, budget_calls: int = 40, budget_tokens: int = 200_000):
        self.llm = llm or get_llm()
        self.kb = kb or get_kb()
        self.extractor = EvidenceExtractor(self.llm, self.kb)
        self.navigator = HierarchyNavigator(self.llm, self.kb)
        self.critic = EvidenceCritic(self.llm, self.kb)
        self.arbiter = Arbiter(cfg)
        self.max_workers = max_workers
        self.budget_calls, self.budget_tokens = budget_calls, budget_tokens

    # ------------------------------------------------------------------ nodes
    def n_extract(self, s: CaseState) -> dict:
        try:
            fs = self.extractor.run(s["note"], self.budget, self.audit)
        except BudgetExceeded:
            return {"findings": {}, "budget_exhausted": True}
        return {"findings": {f.fid: f for f in fs}}

    def n_plan(self, s: CaseState) -> dict:
        """Route findings by assertion policy before spending anything on them."""
        note: Note = s["note"]
        todo = []
        for f in s["findings"].values():
            if f.assertion == "negated":
                self.audit.log("supervisor", "skip", finding=f.fid, quote=f.quote, why="negated")
            elif f.assertion == "uncertain" and note.setting in ("outpatient", "ed"):
                self.audit.log("supervisor", "skip", finding=f.fid, quote=f.quote,
                               why="uncertain dx not coded in outpatient/ED (OGCR IV.H)")
            else:
                todo.append({"finding_ids": [f.fid], "hint": None, "exclude": []})
        self.audit.log("supervisor", "plan", n_findings=len(s["findings"]), n_workers=len(todo),
                       effort="small" if len(todo) <= 3 else "normal")
        return {"to_navigate": todo, "round": 0, "choices": [], "rejected": [], "critic": {}}

    def n_navigate(self, s: CaseState) -> dict:
        jobs = [(fid, t.get("hint"), set(t.get("exclude", []))) for t in s["to_navigate"] for fid in t["finding_ids"]]

        def work(job):
            fid, hint, exclude = job
            try:
                return self.navigator.run(s["findings"][fid], self.budget, self.audit, s["note"].setting, hint, exclude)
            except BudgetExceeded:
                self.audit.log("supervisor", "budget_exhausted", finding=fid)
                return "BUDGET"

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            results = list(ex.map(work, jobs))
        new = [r for r in results if isinstance(r, CodeChoice)]
        return {"choices": list(s.get("choices", [])) + new, "to_navigate": [],
                "budget_exhausted": s.get("budget_exhausted", False) or "BUDGET" in results}

    def n_assemble(self, s: CaseState) -> dict:
        choices, log = G.combine(s["choices"], s["findings"], self.kb)
        for entry in log:
            self.audit.log("guideline_engine", "combine", **entry)
        return {"choices": choices, "combine_log": list(s.get("combine_log", [])) + log}

    def n_verify(self, s: CaseState) -> dict:
        note: Note = s["note"]
        issues = G.check(s["choices"], s["findings"], note.text, note.setting, self.kb)
        self.audit.log("guideline_engine", "check", issues=[i.to_dict() for i in issues])
        return {"issues": issues}

    def n_critique(self, s: CaseState) -> dict:
        from .agents.arbiter import confidence
        by = {}
        for i in s["issues"]:
            by.setdefault(i.code, []).append(i)
        items = []
        for ch in s["choices"]:
            iss = by.get(ch.code, [])
            if ch.code in s.get("critic", {}) or any(i.severity == "block" for i in iss):
                continue
            warns = [i for i in iss if i.severity == "warn"]
            if warns or confidence(ch, iss, s["findings"]) < self.arbiter.cfg.accept_threshold:
                items.append((ch, warns))
        critic = dict(s.get("critic", {}))
        try:
            critic.update(self.critic.run(items, s["findings"], s["note"].text, self.budget, self.audit))
        except BudgetExceeded:
            return {"budget_exhausted": True}
        return {"critic": critic}

    def n_arbitrate(self, s: CaseState) -> dict:
        choices, repairs = self.arbiter.decide(s["choices"], s["issues"], s["findings"], s.get("critic", {}),
                                               s["round"], self.audit)
        live = [c for c in choices if c.status in ("accepted", "review")]
        rejected = list(s.get("rejected", [])) + [c for c in choices if c.status == "rejected"]
        todo = [{"finding_ids": r["finding_ids"], "hint": r["hint"], "exclude": [r["code"]]} for r in repairs]
        return {"choices": live, "rejected": rejected, "to_navigate": todo, "round": s["round"] + 1}

    def n_finalize(self, s: CaseState) -> dict:
        ordered = G.sequence(s["choices"], s["findings"], self.kb)
        decision = self.arbiter.chart_decision(ordered)
        if s.get("budget_exhausted"):
            decision.update(auto_finalize=False, route="human_review", budget_exhausted=True)
        coded_f = {f for c in ordered for f in c.finding_ids} | {f for c in s.get("rejected", []) for f in c.finding_ids}
        uncoded = [f.fid for f in s["findings"].values()
                   if f.fid not in coded_f and f.assertion not in ("negated",)
                   and not (f.assertion == "uncertain" and s["note"].setting in ("outpatient", "ed"))]
        result = {
            "note_id": s["note"].note_id, "setting": s["note"].setting, "llm": self.llm.name,
            "codes": [c.to_dict() for c in ordered],
            "final_codes": [c.code for c in ordered if c.status == "accepted"],
            "review_codes": [c.code for c in ordered if c.status == "review"],
            "rejected": [{"code": c.code, "reasons": c.reasons} for c in s.get("rejected", [])],
            "findings": {k: v.__dict__ for k, v in s["findings"].items()},
            "uncoded_findings": uncoded,
            "decision": decision,
            "usage": self.budget.used.__dict__,
            "kb": self.kb.data_version,
        }
        self.audit.log("supervisor", "finalize", decision=decision, final=result["final_codes"],
                       review=result["review_codes"])
        return {"result": result}

    @staticmethod
    def route_after_arbitrate(s: CaseState) -> str:
        return "repair" if s.get("to_navigate") and not s.get("budget_exhausted") else "finalize"

    # ------------------------------------------------------------------ engines
    def _start(self, note: Note) -> CaseState:
        self.audit = Audit(note.note_id)
        self.budget = Budget(self.budget_calls, self.budget_tokens)
        return {"note": note}

    def run(self, note: Note, engine: str = "python") -> tuple[dict, Audit]:
        s = self._start(note)
        if engine == "langgraph":
            s = self._graph().invoke(s)
            return s["result"], self.audit
        s.update(self.n_extract(s))
        s.update(self.n_plan(s))
        while True:
            for node in (self.n_navigate, self.n_assemble, self.n_verify, self.n_critique, self.n_arbitrate):
                s.update(node(s))
            if self.route_after_arbitrate(s) == "finalize":
                break
        s.update(self.n_finalize(s))
        return s["result"], self.audit

    def _graph(self):
        from langgraph.graph import END, START, StateGraph
        g = StateGraph(CaseState)
        for name, fn in [("extract", self.n_extract), ("plan", self.n_plan), ("navigate", self.n_navigate),
                         ("assemble", self.n_assemble), ("verify", self.n_verify), ("critique", self.n_critique),
                         ("arbitrate", self.n_arbitrate), ("finalize", self.n_finalize)]:
            g.add_node(name, fn)
        g.add_edge(START, "extract")
        g.add_edge("extract", "plan")
        g.add_edge("plan", "navigate")
        g.add_edge("navigate", "assemble")
        g.add_edge("assemble", "verify")
        g.add_edge("verify", "critique")
        g.add_edge("critique", "arbitrate")
        g.add_conditional_edges("arbitrate", self.route_after_arbitrate, {"repair": "navigate", "finalize": "finalize"})
        g.add_edge("finalize", END)
        return g.compile()


def load_note(path: str) -> Note:
    with open(path) as f:
        d = json.load(f)
    return Note(note_id=d["note_id"], text=d["text"], setting=d.get("setting", "outpatient"),
                gold_codes=d.get("gold_codes", []))


def save_outputs(result: dict, audit: Audit, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{result['note_id']}.result.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    audit.write(os.path.join(out_dir, f"{result['note_id']}.audit.jsonl"))
