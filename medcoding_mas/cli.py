"""Command line: run one note, or evaluate a folder of notes with gold codes.

    python -m medcoding_mas run data/notes/n01_dm_ckd_htn.json
    python -m medcoding_mas eval data/notes --engine langgraph
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from .orchestrator import CodingTeam, load_note, save_outputs


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def cmd_run(args):
    team = CodingTeam()
    note = load_note(args.note)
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
    team = CodingTeam()
    paths = sorted(glob.glob(os.path.join(args.dir, "*.json")))
    tp = fp = fn = 0            # auto-accepted codes only
    tp2 = fn2 = 0               # accepted + review (what a human reviewer would see)
    review_load = auto_charts = auto_exact = first_ok = 0
    rows = []
    calls = toks = 0
    for p in paths:
        note = load_note(p)
        gold_first = json.load(open(p)).get("gold_first")
        res, audit = team.run(note, engine=args.engine)
        save_outputs(res, audit, args.out)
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
        calls += res["usage"]["calls"]; toks += res["usage"]["input_tokens"] + res["usage"]["output_tokens"]
        rows.append((note.note_id, sorted(auto), sorted(res["review_codes"]), sorted(gold), res["decision"]["route"]))
    n = len(paths)
    P, R, F = _prf(tp, fp, fn)
    print(f"mode={team.llm.name}  engine={args.engine}  notes={n}")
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
    print(f"LLM usage             {calls} calls, {toks} tokens ({calls / n:.1f} calls/chart)")
    summary = {"mode": team.llm.name, "engine": args.engine, "notes": n, "precision": P, "recall": R, "f1": F,
               "recall_with_review": tp2 / (tp2 + fn2) if tp2 + fn2 else 0, "review_codes_per_chart": review_load / n,
               "auto_finalized": auto_charts, "auto_finalized_exact": auto_exact, "first_listed_correct": first_ok,
               "llm_calls": calls, "llm_tokens": toks, "rows": rows}
    with open(os.path.join(args.out, f"eval_summary_{team.llm.name}_{args.engine}.json"), "w") as f:
        json.dump(summary, f, indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="medcoding_mas")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("note")
    e = sub.add_parser("eval")
    e.add_argument("dir")
    for x in (r, e):
        x.add_argument("--engine", choices=["python", "langgraph"], default="python")
        x.add_argument("--out", default="outputs")
    args = ap.parse_args(argv)
    {"run": cmd_run, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
