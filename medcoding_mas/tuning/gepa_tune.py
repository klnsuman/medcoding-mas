"""GEPA prompt tuning for the Extractor, Navigator and Critic, one agent at a time.

    python -m medcoding_mas tune --agent all                       # needs MEDCODING_LLM=anthropic|azure + keys
    python -m medcoding_mas tune --agent navigator --auto medium
    python -m medcoding_mas tune --agent all --dry-run             # no model: exercises the whole loop offline

For each agent:
  1. build examples from the dev charts (train + Pareto validation set) and the held-out charts (never shown to GEPA)
  2. score the base prompt on dev and held-out
  3. run dspy.GEPA: the task model answers, the metric returns a score plus written feedback, a reflection
     model reads failures and rewrites the agent's system prompt; Pareto selection keeps prompts that win
     on different examples
  4. score the best prompt on dev and held-out
  5. keep it only if held-out F1 did not drop (so dev overfitting does not ship); otherwise write it under
     rejected/ for inspection

Kept prompts go to prompts/tuned/<agent>.json and are picked up at run time (see medcoding_mas/prompts.py).

Models: the task model follows the same env vars as llm.py (MEDCODING_LLM + MEDCODING_MODEL, or the
AZURE_OPENAI_* variables). DSPy calls it through its own client. Override with MEDCODING_TUNE_LM (a DSPy model
string such as "anthropic/<model-id>" or "azure/<deployment>"). The reflection model defaults to the task model;
set MEDCODING_REFLECTION_LM to use a stronger one.
"""
from __future__ import annotations

import argparse
import json
import os

from ..kb import get_kb
from ..prompts import AGENTS, BASE_PROMPTS, get_prompt, prompts_dir, save_tuned
from . import datasets as D
from .metrics import Scorer, prf

LABEL_KEYS = {"extractor": ("gold_codes",), "navigator": ("gold_code", "options", "finding"),
              "critic": ("code", "gold_verdict")}


# ---------------------------------------------------------------- DSPy program
def make_program(agent: str, instructions: str):
    import dspy

    class AgentCall(dspy.Signature):
        """placeholder"""
        task_input: str = dspy.InputField(desc="the message the agent receives at run time")
        json_output: str = dspy.OutputField(desc="a single JSON object, exactly as the agent's contract requires")

    class AgentProgram(dspy.Module):
        def __init__(self):
            super().__init__()
            self.agent = dspy.Predict(AgentCall.with_instructions(instructions))

        def forward(self, task_input: str):
            return self.agent(task_input=task_input)

    AgentProgram.__name__ = f"{agent.title()}Program"
    return AgentProgram()


def instructions_of(program) -> str:
    return program.agent.signature.instructions


# ---------------------------------------------------------------- models
def _lm_from_env(override_var: str):
    import dspy
    explicit = os.getenv(override_var) or os.getenv("MEDCODING_TUNE_LM")
    if explicit:
        return dspy.LM(explicit, max_tokens=16000)
    kind = os.getenv("MEDCODING_LLM", "mock").lower()
    if kind == "anthropic":
        model = os.getenv("MEDCODING_MODEL")
        if not model:
            raise SystemExit("Set MEDCODING_MODEL to the Claude model ID (or MEDCODING_TUNE_LM).")
        return dspy.LM(f"anthropic/{model}", max_tokens=16000)
    if kind == "azure":
        return dspy.LM(f"azure/{os.environ['AZURE_OPENAI_DEPLOYMENT']}",
                       api_key=os.environ["AZURE_OPENAI_API_KEY"], api_base=os.environ["AZURE_OPENAI_ENDPOINT"],
                       api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"), max_tokens=16000)
    raise SystemExit("Tuning needs a model: set MEDCODING_LLM=anthropic or azure (see README), "
                     "or pass --dry-run to exercise the loop offline.")


def offline_answers(agent: str, examples: list[D.Example], notes) -> dict[str, dict]:
    """Dry run: what the offline heuristic agents would answer, keyed by each example's input.
    Used with dspy's DummyLM so GEPA runs end to end without any model."""
    team = D.CodingTeam(llm=D.MockLLM())
    by_note = {n.note_id: n for n in notes}
    ans = {}
    for e in examples:
        if agent == "extractor":
            fs = team.extractor._heuristic(by_note[e.note_id])
            out = {"findings": [{"quote": f.quote, "concept": f.concept, "assertion": f.assertion,
                                 "laterality": f.laterality, "encounter": f.encounter,
                                 "attributes": f.attributes, "in_assessment": f.in_assessment} for f in fs]}
        elif agent == "navigator":
            out = {"code": e.label["options"][0], "confidence": 0.5, "rationale": "top heuristic candidate"}
        else:
            out = {"reviews": [{"code": e.label["code"], "verdict": "support", "reason": "dry run"}]}
        ans[e.task_input] = {"json_output": json.dumps(out)}
    return ans


# ---------------------------------------------------------------- scoring
def make_metric(agent: str, scorer: Scorer):
    import dspy

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
        label = {k: gold[k] for k in LABEL_KEYS[agent]}
        s = scorer.score(agent, label, gold.note_id, getattr(pred, "json_output", "") or "")
        return dspy.Prediction(score=s.score, feedback=s.feedback)

    return metric


def evaluate(agent: str, program, examples: list[D.Example], scorer: Scorer) -> dict:
    tp = fp = fn = 0
    mean = 0.0
    for e in examples:
        try:
            out = program(task_input=e.task_input).json_output
        except Exception as ex:          # a failed call counts as a wrong answer, not a crash
            out = f"ERROR {ex}"
        s = scorer.score(agent, e.label, e.note_id, out)
        tp, fp, fn, mean = tp + s.tp, fp + s.fp, fn + s.fn, mean + s.score
    p, r, f = prf(tp, fp, fn)
    return {"n": len(examples), "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
            "mean_score": round(mean / max(1, len(examples)), 3)}


# ---------------------------------------------------------------- main loop
def tune_agent(agent: str, dev_notes, hold_notes, args) -> dict:
    import dspy
    from dspy.utils.dummies import DummyLM

    kb = get_kb()
    scorer = Scorer(dev_notes + hold_notes, kb)
    dev, hold = D.build(agent, dev_notes), D.build(agent, hold_notes)
    print(f"\n=== {agent}: {len(dev)} dev examples, {len(hold)} held-out examples ===")
    if not dev:
        return {"agent": agent, "skipped": "no dev examples"}

    if args.dry_run:
        task_lm = DummyLM(offline_answers(agent, dev + hold, dev_notes + hold_notes))
        reflection_lm = DummyLM([{"new_instruction": BASE_PROMPTS[agent] + "\n(dry run: unchanged)"}] * 500)
    else:
        task_lm, reflection_lm = _lm_from_env("MEDCODING_TUNE_LM"), _lm_from_env("MEDCODING_REFLECTION_LM")
    dspy.configure(lm=task_lm)

    start = get_prompt(agent) if args.start == "current" else BASE_PROMPTS[agent]
    base = make_program(agent, start)
    before = {"dev": evaluate(agent, base, dev, scorer), "holdout": evaluate(agent, base, hold, scorer)}
    print(f"base   dev F1={before['dev']['f1']:.3f}  held-out F1={before['holdout']['f1']:.3f}")

    budget = {"max_metric_calls": args.max_metric_calls} if args.max_metric_calls else {"auto": args.auto}
    gepa = dspy.GEPA(metric=make_metric(agent, scorer), reflection_lm=reflection_lm, track_stats=True,
                     reflection_minibatch_size=min(3, len(dev)), num_threads=args.threads, seed=args.seed,
                     use_merge=False, log_dir=os.path.join(args.out, "gepa_logs", agent), **budget)
    trainset = [e.to_dspy() for e in dev]
    best = gepa.compile(base, trainset=trainset, valset=trainset)
    after = {"dev": evaluate(agent, best, dev, scorer), "holdout": evaluate(agent, best, hold, scorer)}
    print(f"tuned  dev F1={after['dev']['f1']:.3f}  held-out F1={after['holdout']['f1']:.3f}")

    new_prompt = instructions_of(best)
    changed = new_prompt.strip() != start.strip()
    kept = changed and after["holdout"]["f1"] >= before["holdout"]["f1"] and after["dev"]["f1"] >= before["dev"]["f1"]
    meta = {"scores_before": before, "scores_after": after, "kept": kept, "dry_run": args.dry_run,
            "task_lm": getattr(task_lm, "model", type(task_lm).__name__),
            "reflection_lm": getattr(reflection_lm, "model", type(reflection_lm).__name__),
            "dev_dirs": args.dev, "holdout_dirs": args.holdout,
            "warning": "Tuned on a handful of synthetic notes; expect overfitting. Re-tune on your own labelled charts."}
    path = None
    if changed:                       # kept -> active prompt; not kept -> rejected/ for inspection only
        prev = os.environ.get("MEDCODING_PROMPTS_DIR")
        os.environ["MEDCODING_PROMPTS_DIR"] = args.out if kept else os.path.join(args.out, "rejected")
        try:
            path = save_tuned(agent, new_prompt, meta)
        finally:
            if prev is None:
                os.environ.pop("MEDCODING_PROMPTS_DIR", None)
            else:
                os.environ["MEDCODING_PROMPTS_DIR"] = prev
    verdict = "kept" if kept else ("unchanged" if not changed else "not kept (held-out or dev score dropped)")
    print(f"prompt {verdict}" + (f": {path}" if path else ""))
    return {"agent": agent, "before": before, "after": after, "kept": kept, "changed": changed, "path": path}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="medcoding_mas tune", description=__doc__.split("\n\n")[0])
    ap.add_argument("--agent", choices=list(AGENTS) + ["all"], default="all")
    ap.add_argument("--dev", nargs="+", default=["data/notes"])
    ap.add_argument("--holdout", nargs="+", default=["data/notes_holdout"])
    ap.add_argument("--auto", choices=["light", "medium", "heavy"], default="light", help="GEPA budget preset")
    ap.add_argument("--max-metric-calls", type=int, default=None, help="hard cap on metric calls (overrides --auto)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", choices=["base", "current"], default="base",
                    help="start from the hand-written prompt (base) or the currently active one (current)")
    ap.add_argument("--out", default=None, help="where kept prompts go (default prompts/tuned; dry run: outputs/tuning_dryrun)")
    ap.add_argument("--dry-run", action="store_true", help="no model calls: offline answers via dspy DummyLM")
    args = ap.parse_args(argv)
    try:
        import dspy  # noqa: F401
    except ImportError:
        raise SystemExit("pip install dspy  (GEPA ships with DSPy 3.x)")
    args.out = args.out or ("outputs/tuning_dryrun" if args.dry_run else prompts_dir())
    os.makedirs(args.out, exist_ok=True)

    dev_notes, hold_notes = D.load_notes(args.dev), D.load_notes(args.holdout)
    agents = list(AGENTS) if args.agent == "all" else [args.agent]
    results = [tune_agent(a, dev_notes, hold_notes, args) for a in agents]

    print("\nagent       dev F1 base -> tuned    held-out F1 base -> tuned    prompt")
    for r in results:
        if "before" in r:
            print(f"{r['agent']:<11} {r['before']['dev']['f1']:.3f} -> {r['after']['dev']['f1']:.3f}"
                  f"           {r['before']['holdout']['f1']:.3f} -> {r['after']['holdout']['f1']:.3f}"
                  f"               {'kept' if r['kept'] else 'not kept'}")
    with open(os.path.join(args.out, "tuning_report.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    main()
