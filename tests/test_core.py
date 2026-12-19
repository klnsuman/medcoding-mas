"""Tests for the deterministic pieces and for the LLM code paths (with a scripted stub, no network).

Run:  python -m pytest -q tests      or      python tests/test_core.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from medcoding_mas import guidelines as G
from medcoding_mas import text as T
from medcoding_mas.kb import get_kb, parse_refs
from medcoding_mas.llm import BaseLLM, Budget, BudgetExceeded, Usage
from medcoding_mas.orchestrator import CodingTeam
from medcoding_mas.schemas import CodeChoice, Finding, Note

KB = get_kb()


def _f(fid, quote, text, assertion="present", **kw):
    s = text.index(quote)
    return Finding(fid=fid, quote=quote, start=s, end=s + len(quote), concept=quote.lower(), assertion=assertion, **kw)


def _c(code, fids):
    return CodeChoice(code=code, description=KB.describe(code), finding_ids=fids, path=[code], decisiveness=0.9)


# ---------------------------------------------------------------- knowledge base
def test_refs_and_hierarchy():
    r = parse_refs("code to identify stage (N18.1-N18.4, N18.9)")
    assert r[0].matches("N18.31") and not r[0].matches("N18.5") and r[1].matches("N18.9")
    assert KB.is_billable("E11.22") and not KB.is_billable("E11.2")


# ---------------------------------------------------------------- text
def test_assertion_status():
    t = "HPI: Denies chest pain. Chest pain, rule out angina.\nFamily history: Colon cancer in father."
    assert T.assertion(t, t.index("chest pain"), t.index("chest pain") + 10) == "negated"
    assert T.assertion(t, t.index("angina"), t.index("angina") + 6) == "uncertain"
    assert T.assertion(t, t.index("Colon"), t.index("Colon") + 12) == "family"


def test_grounding_rejects_invented_quote():
    t = "Assessment: Acute appendicitis."
    assert T.ground(t, "acute appendicitis") is not None
    assert T.ground(t, "perforated appendix with abscess") is None


# ---------------------------------------------------------------- guideline engine
def test_hypertension_ckd_combination():
    t = "Assessment: Hypertension. Chronic kidney disease stage 4."
    fs = {"F1": _f("F1", "Hypertension", t), "F2": _f("F2", "Chronic kidney disease stage 4", t)}
    out, log = G.combine([_c("I10", ["F1"]), _c("N18.4", ["F2"])], fs, KB)
    assert sorted(c.code for c in out) == ["I12.9", "N18.4"] and log[0]["rule"] == "HTN_CKD"


def test_hf_htn_ckd_combination_and_sequence():
    t = "Diagnoses: Systolic heart failure, acute on chronic. Hypertension. CKD stage 3a."
    fs = {k: _f(k, q, t, in_assessment=True) for k, q in
          [("F1", "Systolic heart failure"), ("F2", "Hypertension"), ("F3", "CKD stage 3a")]}
    out, _ = G.combine([_c("I50.23", ["F1"]), _c("I10", ["F2"]), _c("N18.31", ["F3"])], fs, KB)
    assert sorted(c.code for c in out) == ["I13.0", "I50.23", "N18.31"]
    assert G.sequence(out, fs, KB)[0].code == "I13.0"     # I50 'code first' / I13 'use additional'


def test_excludes1_type1_vs_type2():
    t = "Type 1 diabetes. Type 2 diabetes."
    fs = {"F1": _f("F1", "Type 1 diabetes", t), "F2": _f("F2", "Type 2 diabetes", t)}
    issues = G.check([_c("E10.9", ["F1"]), _c("E11.9", ["F2"])], fs, t, "outpatient", KB)
    assert any(i.rule_id == "EXCLUDES1" for i in issues)


def test_uncertain_outpatient_vs_inpatient():
    t = "Assessment: probable pneumonia."
    fs = {"F1": _f("F1", "pneumonia", t, assertion="uncertain")}
    out_iss = G.check([_c("J18.9", ["F1"])], fs, t, "outpatient", KB)
    in_iss = G.check([_c("J18.9", ["F1"])], fs, t, "inpatient", KB)
    assert any(i.rule_id == "UNCERTAIN_OUTPATIENT" and i.severity == "block" for i in out_iss)
    assert not any(i.severity == "block" for i in in_iss)


def test_symptom_integral_and_laterality():
    t = "Fever. Pneumonia. Fracture of left radius."
    fs = {"F1": _f("F1", "Fever", t), "F2": _f("F2", "Pneumonia", t),
          "F3": _f("F3", "Fracture of left radius", t, laterality="left", encounter="initial")}
    issues = G.check([_c("R50.9", ["F1"]), _c("J18.9", ["F2"]), _c("S52.501A", ["F3"])], fs, t, "ed", KB)
    ids = {(i.code, i.rule_id) for i in issues}
    assert ("R50.9", "SYMPTOM_INTEGRAL") in ids and ("S52.501A", "LATERALITY_MISMATCH") in ids


# ---------------------------------------------------------------- LLM paths with a scripted stub
class StubLLM(BaseLLM):
    """Plays the model: one hallucinated finding, one out-of-list code, one critic verdict."""
    name, offline = "stub", False

    def __init__(self):
        self.calls = []

    def _call(self, system, user, effort, max_tokens):
        self.calls.append(system.split("\n")[0])
        if "Evidence Extractor" in system:
            out = {"findings": [
                {"quote": "Acute appendicitis", "concept": "acute appendicitis", "assertion": "present",
                 "in_assessment": True},
                {"quote": "right lower quadrant pain", "concept": "right lower quadrant pain", "assertion": "present"},
                {"quote": "perforated appendix with abscess", "concept": "perforated appendicitis",
                 "assertion": "present"}]}           # not in the note -> must be dropped
        elif "Hierarchy Navigator" in system:
            if "appendicitis" in user.split("Candidates")[0]:
                out = {"code": "K35.80", "confidence": 0.9, "rationale": "acute appendicitis, no detail"}
            else:
                out = {"code": "Z99.999", "confidence": 0.9, "rationale": "invented"}   # closed-world violation
        elif "Evidence Critic" in system:
            out = {"reviews": []}
        else:
            out = {}
        return json.dumps(out), Usage(100, 20, 1)


def test_llm_paths_with_stub():
    team = CodingTeam(llm=StubLLM())
    note = Note("stub", "HPI: right lower quadrant pain since morning.\nAssessment: Acute appendicitis.", "ed")
    res, audit = team.run(note)
    acts = [e["action"] for e in audit.events]
    ext = next(e for e in audit.events if e["agent"] == "evidence_extractor")
    assert ext["ungrounded_dropped"] == ["perforated appendix with abscess"]
    assert "closed_world_violation" in acts
    assert "K35.80" in res["final_codes"]
    assert all(c["code"] != "Z99.999" for c in res["codes"])
    assert res["usage"]["calls"] >= 3


def test_budget_guard():
    b = Budget(max_calls=1)
    b.charge(Usage(1, 1, 1))
    try:
        b.check()
        assert False, "budget should be exhausted"
    except BudgetExceeded:
        pass


def test_offline_end_to_end_and_engines_agree():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "notes", "n05_hf_htn_ckd.json")
    from medcoding_mas.orchestrator import load_note
    note = load_note(path)
    team = CodingTeam()
    a, _ = team.run(note, engine="python")
    try:
        import langgraph  # noqa: F401
    except ImportError:
        return
    b, _ = team.run(note, engine="langgraph")
    assert a["final_codes"] == b["final_codes"]


def test_provider_wiring_without_network():
    """Real SDK clients against a fake HTTP transport: checks request shape and response parsing."""
    try:
        import anthropic, httpx, openai  # noqa: F401
    except ImportError:
        return
    from medcoding_mas.llm import AnthropicLLM, AzureOpenAILLM
    seen = {}

    def claude(req):
        seen["claude"] = json.loads(req.content)
        return hx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "test-model",
            "content": [{"type": "text", "text": '{"code": "K35.80"}'}], "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 11, "output_tokens": 5}})

    try:
        import httpx2 as hx   # newer anthropic SDKs ship on httpx2
    except ImportError:
        hx = httpx
    llm = AnthropicLLM(model="test-model", client=anthropic.Anthropic(api_key="test", http_client=hx.Client(transport=hx.MockTransport(claude))))
    data, u = llm.complete_json("sys", "user", effort="low")
    body = seen["claude"]
    assert data == {"code": "K35.80"} and u.input_tokens == 11
    assert body["model"] == "test-model" and body["output_config"] == {"effort": "low"} and body["fallbacks"] == "default"

    def azure(req):
        seen["azure"] = json.loads(req.content)
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": '{"code": "N39.0"}'}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}})

    az = AzureOpenAILLM(client=openai.AzureOpenAI(azure_endpoint="https://example.openai.azure.com", api_key="test",
                                                 api_version="2024-10-21",
                                                 http_client=httpx.Client(transport=httpx.MockTransport(azure))))
    az.deployment = "my-deployment"
    data, u = az.complete_json("sys", "user")
    assert data == {"code": "N39.0"} and u.output_tokens == 3
    assert seen["azure"]["response_format"] == {"type": "json_object"}



# ---------------------------------------------------------------- classifier cascade
from medcoding_mas.prior import JsonPrior, KnnPrior  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
STUB_NOTE = ("HPI: right lower quadrant pain since morning.\nAssessment: Acute appendicitis.", "ed")


def _json_prior(preds):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"stub": preds}, f)
    return JsonPrior(f.name)


def test_knn_prior_is_leave_one_out_and_probabilistic():
    prior = KnnPrior.from_dir(os.path.join(DATA, "notes"))
    from medcoding_mas.orchestrator import load_note
    note = load_note(os.path.join(DATA, "notes", "n06_appendicitis.json"))
    preds = prior.predict(note, k=5)
    assert all(0.0 <= p <= 1.0 for _, p in preds)
    assert [p for _, p in preds] == sorted((p for _, p in preds), reverse=True)
    # K35.80 appears in no other dev note, so a leave-one-out prior cannot predict it
    assert "K35.80" not in {c for c, _ in preds}


def test_cascade_skips_navigator_for_confident_grounded_code():
    note = Note("stub", *STUB_NOTE)
    plain = StubLLM()
    base, _ = CodingTeam(llm=plain).run(note)
    stub = StubLLM()
    team = CodingTeam(llm=stub, prior=_json_prior([{"code": "K35.80", "prob": 0.97}]))
    res, audit = team.run(note)
    assert "K35.80" in res["final_codes"]
    assert res["prior"]["accepted_without_navigator"] == ["K35.80"]
    assert any(e["action"] == "cascade_accept" and e["code"] == "K35.80" for e in audit.events)
    nav = lambda calls: sum(1 for c in calls if "Hierarchy Navigator" in c)
    assert nav(stub.calls) == nav(plain.calls) - 1
    assert res["usage"]["calls"] < base["usage"]["calls"]


def test_cascade_threshold_and_grounding_are_required():
    note = Note("stub", *STUB_NOTE)
    # below accept_prob: no shortcut, but the code still reaches the navigator as a candidate
    low = CodingTeam(llm=StubLLM(), prior=_json_prior([{"code": "K35.80", "prob": 0.5}]))
    res, _ = low.run(note)
    assert res["prior"]["accepted_without_navigator"] == []
    # confident code with no grounded finding (hypertension is not in the note): never coded, reported instead
    ung = CodingTeam(llm=StubLLM(), prior=_json_prior([{"code": "I10", "prob": 0.99}]))
    res, _ = ung.run(note)
    assert "I10" not in {c["code"] for c in res["codes"]}
    assert res["prior"]["unsupported"] == ["I10"]


def test_offline_counts_llm_equivalent_calls():
    from medcoding_mas.orchestrator import load_note
    note = load_note(os.path.join(DATA, "notes", "n05_hf_htn_ckd.json"))
    res, audit = CodingTeam().run(note)
    navs = sum(1 for e in audit.events if e["agent"] == "hierarchy_navigator" and e["action"] == "navigate")
    assert res["usage"]["calls"] == 0
    assert res["usage"]["model_calls"] >= 1 + navs



def test_cascade_needs_code_side_support():
    """'Diabetes follow-up' is fully explained by E11.22 but does not document its CKD, so the cascade must not
    take that shortcut; the code is still reached the normal way (Navigator + Guideline Engine)."""
    import tempfile
    from medcoding_mas.orchestrator import load_note
    note = load_note(os.path.join(DATA, "notes", "n01_dm_ckd_htn.json"))
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({note.note_id: [{"code": "E11.22", "prob": 0.95}]}, f)
    res, audit = CodingTeam(prior=JsonPrior(f.name)).run(note)
    acc = [e for e in audit.events if e["action"] == "cascade_accept"]
    assert not any(e["quote"] == "Diabetes follow-up" for e in acc)
    assert "E11.22" in res["final_codes"]


# ---------------------------------------------------------------- multi-document charts
from medcoding_mas.chart import NoteTypePolicy  # noqa: E402
from medcoding_mas.schemas import Document  # noqa: E402


def _chart(docs, setting="ed"):
    return Note("acct", "", setting, documents=[Document(f"D{i+1}", t, x) for i, (t, x) in enumerate(docs)])


def test_chart_reads_by_trust_and_tags_findings():
    chart = _chart([("triage", "Chief complaint: burning with urination."),
                    ("ed_physician", "Assessment:\n1. Urinary tract infection due to E. coli.")])
    res, audit = CodingTeam().run(chart)
    assert list(res["documents"]["read"][0]) == ["D2", "ed_physician"]
    assert {"N39.0", "B96.20"} <= set(res["final_codes"])
    assert all(f["doc_id"] and f["note_type"] for f in res["findings"].values())
    assert sum(1 for e in audit.events if e["action"] == "document") == 2
    assert res["usage"]["model_calls"] >= 2          # one extractor call per document


def test_physician_wins_conflict_with_triage():
    chart = _chart([("triage", "Chief complaint: pneumonia per family."),
                    ("ed_physician", "Assessment:\n1. No pneumonia.\n2. Acute bronchitis.")])
    res, audit = CodingTeam().run(chart)
    merge = [e for e in audit.events if e["action"] == "merge"]
    assert merge and merge[0]["conflict"] and merge[0]["resolved_by"].startswith("ed_physician")
    assert not any(c["code"].startswith("J18") for c in res["codes"])


def test_nursing_only_diagnosis_is_not_auto_accepted():
    chart = _chart([("nursing", "Patient states history of hypertension, takes lisinopril."),
                    ("ed_physician", "Assessment:\n1. Sprain of left ankle, initial encounter.")])
    res, _ = CodingTeam().run(chart)
    assert "I10" not in res["final_codes"]
    i10 = [c for c in res["codes"] if c["code"] == "I10"]
    assert not i10 or any("NON_PROVIDER_SOURCE" in r for r in i10[0]["reasons"])


def test_documents_over_the_limit_send_chart_to_review():
    docs = [("ed_physician", "Assessment:\n1. Migraine without aura, not intractable.")] + \
           [("nursing", f"Vital signs stable, check {i}.") for i in range(4)]
    res, audit = CodingTeam(note_types=NoteTypePolicy(max_documents=2)).run(_chart(docs))
    assert res["documents"]["read"][0][1] == "ed_physician"      # most trusted read first
    assert len(res["documents"]["skipped"]) == 3
    assert res["decision"]["route"] == "human_review" and res["decision"]["documents_skipped"]

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"{len(fns)} tests passed")
