"""Command line: run one note, or evaluate a folder of notes with gold codes.

    python -m medcoding_mas run data/notes/n01_dm_ckd_htn.json
    python -m medcoding_mas eval data/notes --engine langgraph
    python -m medcoding_mas eval data/notes_holdout --prior knn:data/notes      # with the classifier cascade
    python -m medcoding_mas cascade-report data/notes data/notes_holdout --prior knn:data/notes
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from .orchestrator import CodingTeam, load_note, save_outputs
from .chart import NoteTypePolicy
from .prior import CascadeConfig, get_prior


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _team(args) -> CodingTeam:
    cfg = CascadeConfig(accept_prob=args.accept_prob, min_evidence=args.min_evidence, top_k=args.top_k)
    pol = NoteTypePolicy.from_json(args.note_types) if getattr(args, "note_types", None) else NoteTypePolicy()
    if getattr(args, "max_documents", None):
        pol.max_documents = args.max_documents
    return CodingTeam(prior=get_prior(args.prior), cascade=cfg, note_types=pol)


def cmd_run(args):
    team = _team(args)
    note = load_note(args.note, getattr(args, "flatten_docs", False))
    result, audit = team.run(note, engine=args.engine)
    save_outputs(result, audit, args.out)
    print(f"[mode={result['llm']}] {note.note_id} ({note.setting}) -> route: {result['decision']['route']}")
    for c in result["codes"]:
        ev = "; ".join(result["findings"][f]["quote"] for f in c["finding_ids"] if f in result["findings"])
        print(f"  {c['status']:<9} {c['code']:<9} conf={c['confidence']:.2f}  {c['description'][:60]:<60} <- \"{ev[:60]}\"")
    for r in result["rejected"]:
        print(f"  rejected  {r['code']:<9} {r['reasons'][-1][:100] if r['reasons'] else ''}")
    if note.gold_codes:
        print(f"  gold: {note.gold_codes}")
    print(f"  audit: {os.path.join(args.out, note.note_id + '.audit.jsonl')}  usage: {result['usage']}")


def cmd_eval(args):
    evaluate(_team(args), args.dir, args.engine, args.out, args.prior or "none", verbose=True,
             flatten=args.flatten_docs)


def evaluate(team: CodingTeam, directory: str, engine: str, out: str, prior_tag: str = "none",
             verbose: bool = True, flatten: bool = False) -> dict:
    paths = sorted(glob.glob(os.path.join(directory, "*.json")))
    tp = fp = fn = 0            # auto-accepted codes only
    tp2 = fn2 = 0               # accepted + review (what a human reviewer would see)
    review_load = auto_charts = auto_exact = first_ok = 0
    rows = []
    calls = toks = cascade_codes = 0
    for p in paths:
        note = load_note(p, flatten)
        gold_first = json.load(open(p)).get("gold_first")
        res, audit = team.run(note, engine=engine)
        save_outputs(res, audit, out)
        gold = set(note.gold_codes)
        auto = set(res["final_codes"])
        seen = auto | set(res["review_codes"])
        tp += len(auto & gold); fp += len(auto - gold); fn += len(gold - auto)
        tp2 += len(seen & gold); fn2 += len(gold - seen)
        review_load += len(res["review_codes"])
        if res["decision"]["auto_finalize"]:
            auto_charts += 1
            auto_exact += int(auto == gold)
        ordered = [c["code"] for c in res["codes"] if c["status"] in ("accepted", "review")]
        first_ok += int(bool(ordered) and ordered[0] == gold_first)
        calls += res["usage"]["model_calls"]; toks += res["usage"]["input_tokens"] + res["usage"]["output_tokens"]
        cascade_codes += len(res["prior"]["accepted_without_navigator"])
        rows.append((note.note_id, sorted(auto), sorted(res["review_codes"]), sorted(gold), res["decision"]["route"]))
    n = len(paths)
    P, R, F = _prf(tp, fp, fn)
    summary = {"mode": team.llm.name, "engine": engine, "prior": prior_tag, "notes": n, "precision": P, "recall": R,
               "f1": F, "recall_with_review": tp2 / (tp2 + fn2) if tp2 + fn2 else 0,
               "review_codes_per_chart": review_load / n, "auto_finalized": auto_charts,
               "auto_finalized_exact": auto_exact, "first_listed_correct": first_ok, "model_calls": calls,
               "model_calls_kind": "measured" if not team.llm.offline else "llm-equivalent (offline, counted)",
               "llm_tokens": toks, "codes_accepted_without_navigator": cascade_codes, "rows": rows}
    tag = "" if prior_tag == "none" else "_cascade"
    with open(os.path.join(out, f"eval_summary_{team.llm.name}_{engine}{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if not verbose:
        return summary
    print(f"mode={team.llm.name}  engine={engine}  prior={prior_tag}  notes={n}")
    print(f"{'note':<30} {'auto-accepted':<32} {'review':<22} {'gold':<32} route")
    for nid, a, r, g, route in rows:
        mark = "OK " if set(a) == set(g) else "   "
        print(f"{mark}{nid:<27} {','.join(a):<32} {','.join(r):<22} {','.join(g):<32} {route}")
    print()
    print(f"auto-accepted codes   micro P={P:.3f} R={R:.3f} F1={F:.3f}  (tp={tp} fp={fp} fn={fn})")
    print(f"recall incl. review   R={tp2 / (tp2 + fn2) if tp2 + fn2 else 0:.3f}  (codes a human reviewer gets to see)")
    print(f"review load           {review_load / n:.2f} codes/chart")
    print(f"auto-finalized charts {auto_charts}/{n}, of which exactly correct {auto_exact}/{auto_charts or 1}")
    print(f"first-listed correct  {first_ok}/{n}")
    kind = "measured" if not team.llm.offline else "LLM-equivalent, counted offline"
    print(f"model calls           {calls} ({calls / n:.1f}/chart, {kind}), {toks} tokens")
    if prior_tag != "none":
        print(f"cascade               {cascade_codes} codes accepted without a navigator call")
    return summary


def _label(spec: str) -> str:
    if spec == "none":
        return "off"
    kind, _, arg = spec.partition(":")
    return kind if kind != "json" else os.path.splitext(os.path.basename(arg))[0]


def cmd_cascade_report(args):
    """Same notes, same thresholds: no prior vs each given prior. Writes outputs/<set>_<prior>/ and a markdown table."""
    priors = ["none"] + (args.prior or ["knn:data/notes"])
    lines = ["| Set | Prior | Auto-accepted P / R / F1 | Recall incl. review | Auto-finalized (exact) | "
             "Model calls / chart | Codes that skipped the Navigator |", "|---|---|---|---|---|---|---|"]
    for d in args.dirs:
        name = os.path.basename(os.path.normpath(d))
        name = {"notes": "dev", "notes_holdout": "holdout"}.get(name, name)
        for prior in priors:
            a = argparse.Namespace(**{**vars(args), "prior": prior})
            out = os.path.join(args.out, name if prior == "none" else f"{name}_{_label(prior)}")
            os.makedirs(out, exist_ok=True)
            sm = evaluate(_team(a), d, args.engine, out, prior, verbose=False)
            lines.append(f"| {name} ({sm['notes']}) | {_label(prior)} | "
                         f"{sm['precision']:.2f} / {sm['recall']:.2f} / {sm['f1']:.2f} | "
                         f"{sm['recall_with_review']:.2f} | {sm['auto_finalized']}/{sm['notes']} "
                         f"({sm['auto_finalized_exact']}) | {sm['model_calls'] / sm['notes']:.1f} | "
                         f"{sm['codes_accepted_without_navigator']} |")
    kind = "counted offline as LLM-equivalent calls" if os.getenv("MEDCODING_LLM", "mock") == "mock" else "measured"
    lines += ["", f"Thresholds: accept_prob={args.accept_prob}, min_evidence={args.min_evidence}, top_k={args.top_k}. "
              f"Model calls {kind}."]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "cascade_report.md"), "w") as f:
        f.write(text)
    print(text)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["tune"]:                       # GEPA prompt tuning has its own options
        from .tuning.gepa_tune import main as tune_main
        return tune_main(argv[1:])
    ap = argparse.ArgumentParser(prog="medcoding_mas")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("note")
    e = sub.add_parser("eval")
    e.add_argument("dir")
    c = sub.add_parser("cascade-report")
    c.add_argument("dirs", nargs="+")
    sub.add_parser("tune", help="GEPA prompt tuning (see: python -m medcoding_mas tune --help)")
    for x in (r, e, c):
        x.add_argument("--engine", choices=["python", "langgraph"], default="python")
        x.add_argument("--out", default="outputs")
        if x is c:
            x.add_argument("--prior", action="append", help="repeatable: knn:<dir> | json:<file>")
        else:
            x.add_argument("--prior", default=None, help="none | knn:<dir of labelled notes> | json:<predictions file>")
        x.add_argument("--accept-prob", type=float, default=CascadeConfig.accept_prob)
        x.add_argument("--min-evidence", type=float, default=CascadeConfig.min_evidence)
        x.add_argument("--top-k", type=int, default=CascadeConfig.top_k)
        x.add_argument("--note-types", default=None, help="JSON NoteTypePolicy (trust map, limits)")
        x.add_argument("--max-documents", type=int, default=None)
        x.add_argument("--flatten-docs", action="store_true",
                       help="join a chart's documents into one text, no per-document handling (before/after)")
    args = ap.parse_args(argv)
    {"run": cmd_run, "eval": cmd_eval, "cascade-report": cmd_cascade_report}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
