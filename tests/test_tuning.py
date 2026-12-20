"""Tests for prompt tuning: the prompt registry, per-agent datasets and metrics, a GEPA dry run (no model),
and that a tuned prompt is what the agent actually sends at run time.

Run:  python -m pytest -q tests      or      python tests/test_tuning.py
The GEPA test is skipped when DSPy is not installed.
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from medcoding_mas import prompts as P
from medcoding_mas.llm import BaseLLM, Usage
from medcoding_mas.orchestrator import CodingTeam, load_note
from medcoding_mas.schemas import Note
from medcoding_mas.tuning import datasets as D
from medcoding_mas.tuning.metrics import Scorer

HERE = os.path.dirname(__file__)
DEV = os.path.join(HERE, "..", "data", "notes")
HOLD = os.path.join(HERE, "..", "data", "notes_holdout")


class _Env:
    """Set env vars for one block and restore them after."""
    def __init__(self, **kv):
        self.kv, self.old = kv, {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.old[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _notes(*names, d=DEV):
    return [load_note(os.path.join(d, n + ".json"), flatten=True) for n in names]


# ---------------------------------------------------------------- prompt registry
def test_prompt_registry_modes():
    with tempfile.TemporaryDirectory() as tmp, _Env(MEDCODING_PROMPTS_DIR=tmp, MEDCODING_PROMPTS=None):
        assert P.get_prompt("navigator") == P.BASE_PROMPTS["navigator"] and P.prompt_source("navigator") == "base"
        P.save_tuned("navigator", "TUNED NAVIGATOR PROMPT", {"kept": True})
        assert P.get_prompt("navigator") == "TUNED NAVIGATOR PROMPT"
        assert P.prompt_source("navigator").startswith("tuned:")
        rec = P.load_tuned("navigator")
        assert rec["base_prompt_sha"] == P.base_hash("navigator") and rec["kept"] is True
        with _Env(MEDCODING_PROMPTS="base"):
            assert P.get_prompt("navigator") == P.BASE_PROMPTS["navigator"]
        with _Env(MEDCODING_PROMPTS="tuned"):
            try:
                P.get_prompt("critic")
                assert False, "missing tuned prompt must raise in tuned mode"
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------- datasets
def test_dataset_builders():
    notes = _notes("n01_dm_ckd_htn", "n05_hf_htn_ckd", "n02_pneumonia_asthma")
    ex = D.build("extractor", notes)
    assert len(ex) == 3 and "NOTE:" in ex[0].task_input and ex[0].label["gold_codes"]
    nav = D.build("navigator", notes)
    assert nav and all(e.label["gold_code"] in e.label["options"] for e in nav)
    assert all("Candidates:" in e.task_input for e in nav)
    # a hypertension finding is labelled I10: the guideline engine (not the navigator) makes it I12.9 / I13.0
    assert any(e.label["gold_code"] == "I10" for e in nav)
    cr = D.build("critic", notes)
    assert {e.label["gold_verdict"] for e in cr} == {"support", "reject"}      # the R06.02 symptom in n05
    assert all(e.task_input.startswith("CODE ") for e in cr)


# ---------------------------------------------------------------- metrics
def test_metrics_scores_and_feedback():
    notes = _notes("n06_appendicitis")
    sc = Scorer(notes)
    good = json.dumps({"findings": [{"quote": "Acute appendicitis", "concept": "acute appendicitis",
                                     "assertion": "present", "in_assessment": True}]})
    s = sc.score("extractor", {"gold_codes": ["K35.80"]}, "n06_appendicitis", good)
    assert s.score == 1.0 and (s.tp, s.fp, s.fn) == (1, 0, 0)
    invented = json.dumps({"findings": [{"quote": "perforated appendix", "concept": "perforated appendicitis"}]})
    s = sc.score("extractor", {"gold_codes": ["K35.80"]}, "n06_appendicitis", invented)
    assert s.score == 0.0 and "not found verbatim" in s.feedback and "K35.80" in s.feedback
    assert sc.score("extractor", {"gold_codes": ["K35.80"]}, "n06_appendicitis", "not json").score == 0.0

    lab = {"gold_code": "K35.80", "options": ["K35.80", "K35.890", "K37"], "finding": "Acute appendicitis"}
    assert sc.score("navigator", lab, "n06_appendicitis", '{"code": "K35.80"}').score == 1.0
    s = sc.score("navigator", lab, "n06_appendicitis", '{"code": "K35.890"}')
    assert s.score == 0.3 and "level of detail" in s.feedback
    s = sc.score("navigator", lab, "n06_appendicitis", '{"code": "K35.2"}')
    assert s.score == 0.0 and "not in the candidate list" in s.feedback

    s = sc.score("critic", {"code": "R11.0", "gold_verdict": "reject"}, "n06_appendicitis",
                 '{"reviews": [{"code": "R11.0", "verdict": "reject", "reason": "integral"}]}')
    assert s.score == 1.0 and s.tp == 1
    s = sc.score("critic", {"code": "K35.80", "gold_verdict": "support"}, "n06_appendicitis",
                 '{"reviews": [{"code": "K35.80", "verdict": "reject", "reason": "?"}]}')
    assert s.score == 0.0 and s.fp == 1 and "belongs on the claim" in s.feedback


# ---------------------------------------------------------------- GEPA end to end, no model
def test_gepa_dry_run():
    try:
        import dspy  # noqa: F401
    except ImportError:
        return
    from medcoding_mas.tuning.gepa_tune import main
    with tempfile.TemporaryDirectory() as tmp:
        dev, hold = os.path.join(tmp, "dev"), os.path.join(tmp, "hold")
        os.makedirs(dev), os.makedirs(hold)
        for n in ("n01_dm_ckd_htn", "n06_appendicitis", "n09_uti_ecoli"):
            with open(os.path.join(DEV, n + ".json")) as a, open(os.path.join(dev, n + ".json"), "w") as b:
                b.write(a.read())
        with open(os.path.join(HOLD, "h04_bronchitis.json")) as a, open(os.path.join(hold, "h04.json"), "w") as b:
            b.write(a.read())
        out = os.path.join(tmp, "out")
        res = main(["--agent", "extractor", "--dev", dev, "--holdout", hold, "--dry-run",
                    "--max-metric-calls", "12", "--threads", "1", "--out", out])
        r = res[0]
        assert r["before"]["dev"]["n"] == 3 and r["before"]["holdout"]["n"] == 1
        assert r["kept"] is False                         # a dry run never ships a prompt
        assert not os.path.exists(os.path.join(out, "extractor.json"))
        assert json.load(open(os.path.join(out, "tuning_report.json")))[0]["agent"] == "extractor"


# ---------------------------------------------------------------- the tuned prompt is what gets sent
class _RecordingLLM(BaseLLM):
    name, offline = "recording", False

    def __init__(self):
        self.systems = []

    def _call(self, system, user, effort, max_tokens):
        self.systems.append(system)
        if "Candidates" in user:
            code = user.split("Candidates:\n- ")[1].split(":")[0]
            return json.dumps({"code": code, "confidence": 0.9}), Usage(10, 5, 1)
        if "NOTE:" in user:
            return json.dumps({"findings": [{"quote": "Acute appendicitis", "concept": "acute appendicitis",
                                             "assertion": "present", "in_assessment": True}]}), Usage(10, 5, 1)
        return json.dumps({"reviews": []}), Usage(10, 5, 1)


def test_runtime_uses_tuned_prompt():
    with tempfile.TemporaryDirectory() as tmp, _Env(MEDCODING_PROMPTS_DIR=tmp, MEDCODING_PROMPTS=None):
        P.save_tuned("navigator", "You are the Hierarchy Navigator. TUNED-MARKER", {"kept": True})
        llm = _RecordingLLM()
        res, audit = CodingTeam(llm=llm).run(Note("t", "Assessment: Acute appendicitis.", "ed"))
        assert any("TUNED-MARKER" in s for s in llm.systems)                  # navigator used the tuned prompt
        assert any(P.BASE_PROMPTS["extractor"] in s for s in llm.systems)     # extractor kept its base prompt
        nav = [e for e in audit.events if e["agent"] == "hierarchy_navigator" and e["action"] == "navigate"]
        assert nav and nav[0]["prompt"].startswith("tuned:")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"{len(fns)} tests passed")
