"""Write SIMULATED classifier priors (JSON) to stress-test the cascade. Not a model.

There is no trained ICD-10 classifier in this public repo, and the KnnPrior stand-in has only 11 notes to learn
from. To see how the cascade behaves with a classifier of a given quality, this script builds priors from the
gold labels with injected errors, deterministically (fixed seed):

  hit_rate    share of gold codes the "classifier" is confident about (prob 0.92-0.99); the rest get 0.30-0.70
  near_miss   share of gold codes ALSO paired with a confident wrong sibling (same category, other leaf):
              the dangerous error, because the note does mention the condition
  decoy       chance per note of one confident code taken from another note: an error with no evidence

Use the output only to compare cascade on/off under known conditions; real numbers need a real classifier.

    python scripts/simulate_prior.py --name sim_good  --hit-rate 0.9 --near-miss 0.1  --decoy 0.2
    python scripts/simulate_prior.py --name sim_noisy --hit-rate 0.6 --near-miss 0.3  --decoy 0.6
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from medcoding_mas.kb import get_kb  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dirs", nargs="+", default=["data/notes", "data/notes_holdout"])
    ap.add_argument("--hit-rate", type=float, default=0.9)
    ap.add_argument("--near-miss", type=float, default=0.1)
    ap.add_argument("--decoy", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/priors")
    a = ap.parse_args(argv)
    rng, kb = random.Random(a.seed), get_kb()
    notes = []
    for d in a.dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            with open(p) as f:
                notes.append(json.load(f))
    all_gold = sorted({c for n in notes for c in n["gold_codes"]})
    preds, stats = {}, {"gold": 0, "confident_gold": 0, "near_miss": 0, "decoy": 0}
    for n in notes:
        gold, out = n["gold_codes"], {}
        for c in gold:
            stats["gold"] += 1
            if rng.random() < a.hit_rate:
                out[c] = round(rng.uniform(0.92, 0.99), 3)
                stats["confident_gold"] += 1
            else:
                out[c] = round(rng.uniform(0.30, 0.70), 3)
            if rng.random() < a.near_miss:
                sibs = [s for s in kb.leaf_descendants(kb.category(c)) if s != c and s not in gold]
                if sibs:
                    out[rng.choice(sibs)] = round(rng.uniform(0.90, 0.97), 3)
                    stats["near_miss"] += 1
        if rng.random() < a.decoy:
            others = [c for c in all_gold if c not in gold and c not in out]
            out[rng.choice(others)] = round(rng.uniform(0.90, 0.97), 3)
            stats["decoy"] += 1
        preds[n.get("account_id") or n["note_id"]] = [{"code": c, "prob": p} for c, p in sorted(out.items(), key=lambda x: -x[1])]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.name}.json")
    with open(path, "w") as f:
        json.dump({"_about": {"simulated": True, "args": vars(a), "stats": stats}, **preds}, f, indent=1)
    print(path, stats)


if __name__ == "__main__":
    main()
