# medcoding-mas

A multi-agent ICD-10-CM coding prototype built only on public material: the CDC/NCHS ICD-10-CM tabular list
(via the `simple_icd_10_cm` package), the public Official Guidelines for Coding and Reporting (cited by section),
and synthetic notes written for this repo. No employer data, code or internal details.

Design, tradeoffs, evaluation plan and interview questions: **[DESIGN.md](DESIGN.md)**.

## What it does

![Architecture: note to Extractor, Supervisor, parallel Navigators, Guideline Engine, Critic, then a per-code Arbiter that repairs, accepts, reviews or rejects](docs/architecture.png)

Editable source: [docs/architecture.mmd](docs/architecture.mmd) (Mermaid; also rendered inline in [DESIGN.md](DESIGN.md)).
Detailed view, top to bottom, with the extraction outputs, the four rule groups and the audit store:
[docs/architecture-detailed.png](docs/architecture-detailed.png) (source: [docs/architecture-detailed.mmd](docs/architecture-detailed.mmd)).

Every output code carries: the exact text span that supports it, the tabular path walked to reach it, the
rules that fired (with guideline section), its confidence, and its status (`accepted`, `review`, `rejected`).
The chart is either `auto_finalize` or `human_review`.

## Quick start

```bash
pip install simple_icd_10_cm            # required (public ICD-10-CM data)
pip install langgraph                   # optional: LangGraph engine
python -m medcoding_mas run  data/notes/n05_hf_htn_ckd.json
python -m medcoding_mas eval data/notes                       # 11 dev notes
python -m medcoding_mas eval data/notes_holdout               # 7 held-out notes
python -m medcoding_mas eval data/notes --engine langgraph    # same nodes as a LangGraph StateGraph
python tests/test_core.py                                     # or: python -m pytest -q tests

# classifier cascade (see below)
python -m medcoding_mas eval data/notes_holdout --prior json:data/priors/sim_good.json
python -m medcoding_mas cascade-report data/notes data/notes_holdout \
    --prior knn:data/notes --prior json:data/priors/sim_good.json --prior json:data/priors/sim_noisy.json
```

The first run builds a BM25 index of ~98K ICD-10-CM entries in `.cache/` (about 3 seconds).

## Choosing the model

| `MEDCODING_LLM` | What runs | Needs |
|---|---|---|
| `mock` (default) | **Offline mode.** No model. Extractor, navigator and critic use deterministic heuristics; the guideline engine, arbiter, routing, repair loop and audit are the real thing. | nothing |
| `anthropic` | Claude through the `anthropic` SDK. Set the model ID with `MEDCODING_MODEL`. Effort per agent: extractor `medium`, navigator `low`, critic `high`. Server-side refusal fallback is on. | `pip install anthropic`, then `ant auth login` or set `ANTHROPIC_API_KEY` |
| `azure` | Azure OpenAI chat completions in JSON mode | `pip install openai`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`, optional `AZURE_OPENAI_API_VERSION` |

Per-chart spend is capped by `Budget` (default 40 calls / 200K tokens, see `CodingTeam(...)`). When the cap is
hit, the chart goes to human review instead of continuing.

## Classifier cascade

An upstream multi-label classifier (for example your own Mamba or attention model) can sit in front of the
agents as a **prior**. It plugs in through `medcoding_mas/prior.py`: anything with
`predict(note, k) -> [(code, probability), ...]`, or a JSON file of precomputed predictions
(`{"note_id": [{"code": "E11.22", "prob": 0.97}, ...]}`), so the model never has to be imported here.

- A prior code **skips the Navigator** only when its probability is at least `accept_prob`, it is in the
  finding's own closed candidate list, and the evidence clears `min_evidence` in both directions: the code
  explains the finding, and the sentence documents what the code claims. It still goes through the Guideline
  Engine, Critic, Arbiter and audit.
- Every other finding goes to a Navigator as before, with the prior's top-k codes added as candidates when the
  finding gives them some evidence. A Navigator pick that differs from a confident prior code that fit the same
  finding gets a `PRIOR_DISAGREE` warning, which sends it to the Critic.
- A confident prior code with no grounded finding is never coded; it is listed in `result.prior.unsupported`.
- Thresholds are options (`--accept-prob`, `--min-evidence`, `--top-k`) with placeholder defaults (0.9, 0.6, 5).
  Set them from a calibration curve of your classifier.

Results (offline mode, 0 tokens; "model calls" are the calls the LLM path would make on the same branches,
counted, not measured):

| Set | Prior | Auto-accepted P / R / F1 | Model calls / chart | Codes that skipped the Navigator |
|---|---|---|---|---|
| Dev, 11 | none | 1.00 / 0.92 / 0.96 | 7.5 | 0 |
| Dev, 11 | kNN stand-in | 1.00 / 0.92 / 0.96 | 7.5 | 0 |
| Dev, 11 | simulated, good | 1.00 / 0.96 / 0.98 | 5.3 | 15 |
| Dev, 11 | simulated, noisy | 0.96 / 0.88 / 0.92 | 5.8 | 10 |
| Held-out, 7 | none | 0.70 / 0.47 / 0.56 | 7.1 | 0 |
| Held-out, 7 | kNN stand-in | 0.70 / 0.47 / 0.56 | 7.1 | 0 |
| Held-out, 7 | simulated, good | 0.83 / 0.67 / 0.74 | 5.4 | 9 |
| Held-out, 7 | simulated, noisy | 0.75 / 0.60 / 0.67 | 5.7 | 7 |

Read these with care:
- The **kNN stand-in** (`KnnPrior`, leave-one-out over the 11 dev notes) is the only real model here, and it is
  never confident enough to skip anything. It shows the cascade does no harm with a weak prior, nothing more.
- The **simulated** priors (`scripts/simulate_prior.py`, files in `data/priors/`) are built from the gold codes
  with injected errors: "good" is confident on 90% of gold codes with 10% confident wrong siblings and a 20% chance
  of an unrelated confident code per note; "noisy" is 60% / 30% / 60%. They show what the mechanism does with a
  classifier of known quality, not what yours will do.
- The noisy run shows the main risk: a confident wrong sibling (R07.89 instead of R07.9 for "chest pain") passed
  every check and was auto-accepted. Sibling-level errors are what `accept_prob` has to be calibrated against.
- The code-side evidence check was added after a held-out run showed a wrong sibling (E11.3533) getting through,
  so the held-out cascade rows are not fully untouched.

Full table: `outputs/cascade_report.md`; per-chart results and audits in `outputs/<set>_<prior>/`.

## What was verified, and what was not

Verified in the sandbox (no API key was available, so no live model calls were made):

- The whole graph runs end to end in offline mode on all 18 notes, with both engines giving identical results.
- 17 tests pass: guideline rules (HTN+CKD, HTN+HF+CKD and sequencing, Excludes1 type 1 vs type 2, uncertain
  diagnosis outpatient vs inpatient, integral symptoms, laterality), assertion detection, grounding, budget guard,
  and the cascade (a confident grounded code skips the Navigator call, a low-probability or ungrounded one does
  not, a short mention cannot carry a more specific code, offline call counting).
- The LLM code paths run with a scripted stub model: an invented quote is dropped by grounding, an invented
  code is caught by the closed-world check, and usage is counted.
- The Claude and Azure OpenAI adapters were exercised through the real SDKs against a fake HTTP transport:
  request shape (`output_config.effort`, `fallbacks`, JSON mode) and response parsing are checked. That test
  skips itself when the SDKs are not installed, and they were not installed for the cascade build.

Not verified: accuracy with a real model, prompt quality, latency and real token cost. Those need a key and a
real labelled set (see the evaluation plan in DESIGN.md).

## Offline results (heuristic mode, not an LLM)

| Set | Auto-accepted P / R / F1 | Recall incl. review | Charts auto-finalized (exactly right) |
|---|---|---|---|
| Dev, 11 notes (heuristics were tuned on these) | 1.00 / 0.92 / 0.96 | 1.00 | 9 of 11 (9) |
| Held-out, 7 notes (written after tuning stopped) | 0.70 / 0.47 / 0.56 | 0.67 | 2 of 7 (1) |

The gap is the point: the dev numbers show the plumbing and rules work; the held-out numbers show that
hand-tuned heuristics and a 46-entry index stand-in do not generalise. Accuracy has to come from the LLM
extractor/navigator and the full CDC Alphabetic Index. Full reports: `outputs/dev/eval_report.txt`,
`outputs/holdout/eval_report.txt`; every chart's result JSON and audit trail are next to them.

## Layout

```
medcoding_mas/
  kb.py            ICD-10-CM tabular list, hierarchy, BM25, parsed instructional notes (Excludes1, use additional, code first)
  text.py          sections, NegEx-style assertion, laterality/episode/attributes, span grounding
  guidelines.py    deterministic guideline engine: combinations, checks (with citations), sequencing
  llm.py           pluggable LLM (mock | anthropic | azure), JSON parsing, per-chart Budget
  prior.py         classifier prior for the cascade: interface, JsonPrior, KnnPrior stand-in, CascadeConfig
  agents/
    extractor.py   Evidence Extractor (grounded findings; second-opinion assertion)
    navigator.py   Hierarchy Navigator (index + tabular, closed-world choice, flat vs level-wise descent)
    critic.py      Evidence Critic (targeted LLM review of only the codes rules could not settle)
    arbiter.py     confidence, accept / repair / review / reject, chart-level route
  orchestrator.py  Supervisor graph: python engine and LangGraph engine over the same nodes
  audit.py         append-only JSONL audit trail
  cli.py           run / eval / cascade-report
data/
  index_seed.json  46-entry stand-in for the CDC Alphabetic Index (the sandbox could not download the real one)
  notes/           11 synthetic dev notes with gold codes
  notes_holdout/   7 synthetic held-out notes
  priors/          SIMULATED classifier priors for the cascade report (built from gold codes, not a model)
scripts/
  simulate_prior.py  writes the simulated priors
docs/              architecture diagrams, overview and detailed (Mermaid source + PNG)
outputs/           results, audit trails and eval reports from the runs above
tests/test_core.py
```

## Known limits

- `data/index_seed.json` is a tiny hand-entered stand-in. Load the full CDC `icd10cm_index_YYYY.xml` (and the
  Table of Drugs and External Causes index) for real use.
- The integral-symptom map in `guidelines.py` is illustrative; unmapped symptom+diagnosis pairs are routed to
  review rather than dropped.
- Guideline citations point to OGCR sections for a reviewer; check them against the guideline year you code to.
- ICD-10-CM only. ICD-10-PCS and CPT would be separate navigators over their own code systems.
