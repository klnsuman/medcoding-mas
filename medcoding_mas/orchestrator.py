"""Supervisor / orchestrator.

Graph (same node functions for both engines):

    extract -> prior -> plan -> navigate (parallel fan-out) -> assemble -> verify -> critique -> arbitrate
                          |          ^                                                                |
                          |          +---------------- repair (fixable blocks, max N rounds) ---------+
                          |                                                                           v
                          +-- cascade: confident prior code + grounded finding skips navigate     finalize

The prior step is optional (CodingTeam(prior=None) runs the plain agent pipeline).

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
from .kb import DEFAULT_TOKENS, ICD10KB, expand_abbrev, get_kb, tokenize
from . import text as T
from .llm import BaseLLM, Budget, BudgetExceeded, get_llm
from .chart import NON_PROVIDER_OK, NoteTypePolicy, chart_text, merge_findings, reading_plan
from .prior import CascadeConfig, ClassifierPrior
from .schemas import CodeChoice, Document, Issue, Note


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
    documents: dict
    prior: list
    prior_unmatched: list
    prior_conflicts: dict
    result: dict


class CodingTeam:
    def __init__(self, llm: BaseLLM | None = None, kb: ICD10KB | None = None, cfg: ArbiterConfig | None = None,
                 max_workers: int = 8, budget_calls: int = 40, budget_tokens: int = 200_000,
                 prior: ClassifierPrior | None = None, cascade: CascadeConfig | None = None,
                 note_types: NoteTypePolicy | None = None):
        self.llm = llm or get_llm()
        self.note_types = note_types or NoteTypePolicy()
        self.prior = prior
        self.cascade = cascade or CascadeConfig()
        self.kb = kb or get_kb()
        self.extractor = EvidenceExtractor(self.llm, self.kb)
        self.navigator = HierarchyNavigator(self.llm, self.kb)
        self.critic = EvidenceCritic(self.llm, self.kb)
        self.arbiter = Arbiter(cfg)
        self.max_workers = max_workers
        self.budget_calls, self.budget_tokens = budget_calls, budget_tokens

    # ------------------------------------------------------------------ nodes
    def n_extract(self, s: CaseState) -> dict:
        if s["note"].documents:
            return self._extract_documents(s)
        try:
            fs = self.extractor.run(s["note"], self.budget, self.audit)
        except BudgetExceeded:
            return {"findings": {}, "budget_exhausted": True}
        if self.llm.offline:
            self.budget.count_offline(1)
        return {"findings": {f.fid: f for f in fs}}

    def _extract_documents(self, s: CaseState) -> dict:
        """Multi-document chart: read the most trusted documents first (up to max_documents), run the Extractor
        on each document in parallel, tag every finding with its document, then merge across documents."""
        chart: Note = s["note"]
        pol = self.note_types
        read, skipped = reading_plan(chart.documents, pol)
        text, starts = chart_text(read)
        note = Note(chart.note_id, text, chart.setting, chart.gold_codes, chart.documents)

        def work(doc: Document):
            sub = Note(f"{chart.note_id}/{doc.doc_id}", doc.text, chart.setting)
            try:
                fs = self.extractor.run(sub, self.budget, self.audit)
            except BudgetExceeded:
                return doc, None
            if self.llm.offline:
                self.budget.count_offline(1)
            return doc, fs

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            results = list(ex.map(work, read))
        findings, budget_hit = [], False
        for doc, fs in results:
            if fs is None:
                budget_hit = True
                skipped.append(doc)
                continue
            off, trust = starts[doc.doc_id], pol.trust_of(doc.note_type)
            for f in fs:
                f.fid, f.start, f.end = f"{doc.doc_id}.{f.fid}", f.start + off, f.end + off
                f.doc_id, f.note_type, f.trust = doc.doc_id, doc.note_type, trust
            self.audit.log("supervisor", "document", doc_id=doc.doc_id, note_type=doc.note_type, trust=trust,
                           n_findings=len(fs))
            findings += fs
        if skipped:
            self.audit.log("supervisor", "documents_skipped", docs=[(d.doc_id, d.note_type) for d in skipped],
                           why="budget exhausted" if budget_hit else f"over max_documents={pol.max_documents}")
        findings = merge_findings(findings, self.audit)
        docs = {"read": [(d.doc_id, d.note_type) for d in read if d not in skipped],
                "skipped": [(d.doc_id, d.note_type) for d in skipped]}
        out = {"note": note, "findings": {f.fid: f for f in findings}, "documents": docs}
        if budget_hit:
            out["budget_exhausted"] = True
        return out

    def n_prior(self, s: CaseState) -> dict:
        """Ask the upstream classifier for its top-k codes (no LLM call). Invalid or non-billable codes are dropped."""
        if not self.prior:
            return {"prior": []}
        raw = self.prior.predict(s["note"], self.cascade.top_k)
        preds = [(c, p) for c, p in raw if self.kb.valid(c) and self.kb.is_billable(c)]
        self.audit.log("classifier_prior", "predict", model=getattr(self.prior, "name", "prior"), top=preds,
                       dropped=[c for c, _ in raw if c not in dict(preds)])
        return {"prior": preds}

    def _support(self, code: str, f, note_text: str) -> float:
        """Code-side grounding: idf-weighted share of the code's own description words found in the sentence
        around the finding. The Navigator's score answers the other direction (how much of the finding the
        code explains); a short mention like "Diabetes follow-up" is fully explained by E11.22, yet it does
        not document "with diabetic chronic kidney disease"."""
        a, b = T.sentence_bounds(note_text, f.start)
        ctx = set(tokenize(expand_abbrev(note_text[a:b] + " " + f.concept)))
        own = [t for t in set(tokenize(expand_abbrev(self.kb.describe(code)))) if t not in DEFAULT_TOKENS]
        w = sum(self.kb.idf(t) for t in own)
        return sum(self.kb.idf(t) for t in own if t in ctx) / w if w else 0.0

    def _cascade(self, todo: list, s: CaseState) -> tuple[list, list, list, dict]:
        """Accept confident, grounded prior codes without a Navigator call; give the rest the prior as candidates.

        A prior code is accepted for a finding only when (1) its probability >= accept_prob, (2) it is in that
        finding's own closed candidate list (Index + tabular search), and (3) evidence >= min_evidence, where
        evidence is the lower of the Navigator's score (the code explains the finding) and _support (the note
        documents what the code claims). Each prior code and each finding is used at most once.
        """
        cfg, prior = self.cascade, s.get("prior", [])
        extra = [c for c, _ in prior]
        confident = [(c, p) for c, p in prior if p >= cfg.accept_prob]
        todo = [dict(t, extra=extra) for t in todo]
        # score every (confident code, single-finding job) pair, then assign globally: best evidence first,
        # assessment findings before HPI mentions, each code and each finding used at most once
        pairs, conflicts = [], {}
        for i, t in enumerate(todo):
            if len(t["finding_ids"]) != 1 or not confident:
                continue
            f = s["findings"][t["finding_ids"][0]]
            query = self.navigator.query_for(f, t.get("hint"))
            cands, from_index, entry = self.navigator.candidates(f, query, set(t.get("exclude", [])))
            for c, p in confident:
                if c in cands:
                    ev = min(self.navigator.score(query, c, from_index, entry),
                             self._support(c, f, s["note"].text))
                    pairs.append((ev, f.in_assessment, -i, c, p, f))
                    conflicts.setdefault(f.fid, []).append(c)
        accepted, used, taken = [], set(), set()
        for ev, _, neg_i, c, p, f in sorted(pairs, key=lambda x: (-x[0], not x[1], -x[2])):
            if ev < cfg.min_evidence or c in used or -neg_i in taken:
                continue
            ch = self.navigator._choice(c, f, p, mode="classifier-prior")
            ch.source = "classifier_prior"
            ch.reasons.append(f"cascade: prior p={p}, evidence score {ev:.2f}, no navigator call")
            accepted.append(ch)
            used.add(c)
            taken.add(-neg_i)
            conflicts.pop(f.fid, None)
            self.audit.log("supervisor", "cascade_accept", finding=f.fid, quote=f.quote, code=c, prob=p,
                           evidence=round(ev, 3))
        sent = [t for i, t in enumerate(todo) if i not in taken]
        # a confident code that went to another finding is not a disagreement for this one
        conflicts = {fid: [c for c in cs if c not in used] for fid, cs in conflicts.items()}
        conflicts = {fid: cs for fid, cs in conflicts.items() if cs}
        unmatched = [c for c, _ in confident if c not in used]
        if unmatched:
            self.audit.log("supervisor", "cascade_unsupported", codes=unmatched,
                           why="confident prior code with no grounded finding: not coded, reported in result.prior.unsupported")
        self.audit.log("supervisor", "cascade", accepted=[c.code for c in accepted], to_agents=len(sent),
                       prior_candidates=extra)
        return accepted, sent, unmatched, conflicts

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
        pre, unmatched, conflicts = [], [], {}
        if s.get("prior"):
            pre, todo, unmatched, conflicts = self._cascade(todo, s)
        self.audit.log("supervisor", "plan", n_findings=len(s["findings"]), n_workers=len(todo),
                       effort="small" if len(todo) <= 3 else "normal")
        return {"to_navigate": todo, "round": 0, "choices": pre, "rejected": [], "critic": {},
                "prior_unmatched": unmatched, "prior_conflicts": conflicts}

    def n_navigate(self, s: CaseState) -> dict:
        jobs = [(fid, t.get("hint"), set(t.get("exclude", [])), t.get("extra"))
                for t in s["to_navigate"] for fid in t["finding_ids"]]

        def work(job):
            fid, hint, exclude, extra = job
            try:
                return self.navigator.run(s["findings"][fid], self.budget, self.audit, s["note"].setting, hint,
                                          exclude, extra, self.cascade.candidate_evidence)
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
        pol = self.note_types
        for ch in s["choices"]:
            fs = [s["findings"][f] for f in ch.finding_ids if f in s["findings"]]
            if fs and all(f.doc_id for f in fs) and not ch.code.startswith(NON_PROVIDER_OK) \
                    and max(f.trust for f in fs) < pol.min_trust_to_code:
                types = sorted({f.note_type for f in fs})
                issues.append(Issue(ch.code, "NON_PROVIDER_SOURCE", "warn",
                                    f"only documented in {', '.join(types)}; needs provider documentation",
                                    "OGCR I.B.14"))
        if self.cascade.flag_disagreements:
            for ch in s["choices"]:
                fitting = {c for fid in ch.finding_ids for c in s.get("prior_conflicts", {}).get(fid, [])}
                if ch.source == "navigator" and fitting and ch.code not in fitting:
                    issues.append(Issue(ch.code, "PRIOR_DISAGREE", "warn",
                                        f"classifier prior preferred {', '.join(sorted(fitting))} for this finding",
                                        "cascade"))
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
        if self.llm.offline and items:
            self.budget.count_offline(1)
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
        extra = [c for c, _ in s.get("prior", [])]
        todo = [{"finding_ids": r["finding_ids"], "hint": r["hint"], "exclude": [r["code"]], "extra": extra}
                for r in repairs]
        return {"choices": live, "rejected": rejected, "to_navigate": todo, "round": s["round"] + 1}

    def n_finalize(self, s: CaseState) -> dict:
        ordered = G.sequence(s["choices"], s["findings"], self.kb)
        decision = self.arbiter.chart_decision(ordered)
        if s.get("budget_exhausted"):
            decision.update(auto_finalize=False, route="human_review", budget_exhausted=True)
        docs = s.get("documents") or {}
        if docs.get("skipped"):
            decision.update(auto_finalize=False, route="human_review", documents_skipped=docs["skipped"])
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
            "documents": docs,
            "prior": {"top": s.get("prior", []),
                      "accepted_without_navigator": [c.code for c in ordered if c.source == "classifier_prior"],
                      "unsupported": s.get("prior_unmatched", [])},
            "usage": dict(self.budget.used.__dict__, model_calls=self.budget.model_calls()),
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
        s.update(self.n_prior(s))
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
        for name, fn in [("extract", self.n_extract), ("prior", self.n_prior), ("plan", self.n_plan), ("navigate", self.n_navigate),
                         ("assemble", self.n_assemble), ("verify", self.n_verify), ("critique", self.n_critique),
                         ("arbitrate", self.n_arbitrate), ("finalize", self.n_finalize)]:
            g.add_node(name, fn)
        g.add_edge(START, "extract")
        g.add_edge("extract", "prior")
        g.add_edge("prior", "plan")
        g.add_edge("plan", "navigate")
        g.add_edge("navigate", "assemble")
        g.add_edge("assemble", "verify")
        g.add_edge("verify", "critique")
        g.add_edge("critique", "arbitrate")
        g.add_conditional_edges("arbitrate", self.route_after_arbitrate, {"repair": "navigate", "finalize": "finalize"})
        g.add_edge("finalize", END)
        return g.compile()


def load_note(path: str, flatten: bool = False) -> Note:
    """A single note ({"note_id", "text"}) or a multi-document chart ({"account_id", "documents": [{"doc_id",
    "note_type", "text"}]}). flatten=True joins the documents into one text with no per-document handling
    (how the pipeline treated such a chart before multi-document support; used for before/after eval)."""
    with open(path) as f:
        d = json.load(f)
    nid = d.get("account_id") or d["note_id"]
    setting, gold = d.get("setting", "outpatient"), d.get("gold_codes", [])
    if "documents" not in d:
        return Note(note_id=nid, text=d["text"], setting=setting, gold_codes=gold)
    docs = [Document(x["doc_id"], x.get("note_type", "unknown"), x["text"]) for x in d["documents"]]
    if flatten:
        return Note(note_id=nid, text=chart_text(docs)[0], setting=setting, gold_codes=gold)
    return Note(note_id=nid, text="", setting=setting, gold_codes=gold, documents=docs)


def save_outputs(result: dict, audit: Audit, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{result['note_id']}.result.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    audit.write(os.path.join(out_dir, f"{result['note_id']}.audit.jsonl"))
