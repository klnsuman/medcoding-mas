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
python -m pytest -q tests                                     # or: python tests/test_core.py; python tests/test_tuning.py
python -m medcoding_mas tune --agent all --dry-run            # GEPA prompt tuning loop, offline (pip install dspy)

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

## Multi-document charts

A real ED chart is one account with several documents of different note types (triage, nursing, ED physician,
radiology, lab, ...), and the number varies by account. A chart file can hold either one `text` (a single note,
as before) or a list of documents:

```json
{"account_id": "m01_ed_pneumonia_dm", "setting": "ed",
 "documents": [{"doc_id": "D1", "note_type": "triage", "text": "..."},
               {"doc_id": "D3", "note_type": "ed_physician", "text": "..."}],
 "gold_codes": ["J18.9", "E11.9"]}
```

- **Per-document extraction.** The Extractor runs on each document in parallel (one call per document in LLM
  mode). Every finding carries `doc_id`, `note_type` and the note type's trust into the result and the audit
  trail, and its span points into the chart text, where each document sits under a `[doc_id | note_type]` line.
- **Merging.** The same condition stated in several documents becomes one finding from the most trusted note
  type, with `also_in` listing the others. A disagreement is resolved the same way and logged, so a physician's
  "No pneumonia" beats a triage "pneumonia per family".
- **Provider documentation.** A diagnosis found only in low-trust documents (nursing, triage) gets a
  `NON_PROVIDER_SOURCE` warning and goes to review instead of being auto-accepted (OGCR I.B.14; BMI and
  pressure-ulcer stage are exempt).
- **Reading order and limits.** Documents are read most trusted first, up to `max_documents` (default 20). If
  documents are skipped, because of that limit or because the per-chart budget ran out, the chart goes to human
  review and `decision.documents_skipped` lists them.
- **Note types are configurable.** `chart.py` ships a small trust map (ED physician 1.0, consult 0.9, radiology
  0.7, nursing 0.4, triage 0.3, unknown 0.5, ...). These are placeholder values for the demo charts. Pass your own
  list with `--note-types policy.json` (`{"trust": {...}, "default_trust": 0.5, "min_trust_to_code": 0.6,
  "max_documents": 20}`).

Before and after on the five synthetic multi-document ED charts (three in dev, two held out). "Before" joins the
documents into one text (`--flatten-docs`), which is how the pipeline treated them before:

| Charts | Before: P / R / F1 | After: P / R / F1 | Model calls / chart, before → after |
|---|---|---|---|
| Dev, 3 multi-document | 0.80 / 0.67 / 0.73 | 1.00 / 0.67 / 0.80 | 9.3 → 9.7 |
| Held-out, 2 multi-document | 0.00 / 0.00 / 0.00 | 0.50 / 0.33 / 0.40 | 6.5 → 7.5 |

The gains are specific: a nursing-only "history of hypertension" was auto-accepted before and now waits for
review, and the asthma exacerbation in the held-out chart is now coded because the physician's note is read on
its own. Per-document extraction costs about one extra call per document. Single-note charts give the same
results as before. The three dev charts were written while building the feature; the two held-out charts were
written and saved before the first run.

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
| Dev, 14 | none | 1.00 / 0.87 / 0.93 | 8.0 | 0 |
| Dev, 14 | kNN stand-in | 1.00 / 0.87 / 0.93 | 8.0 | 0 |
| Dev, 14 | simulated, good | 1.00 / 0.94 / 0.97 | 5.9 | 17 |
| Dev, 14 | simulated, noisy | 0.93 / 0.87 / 0.90 | 5.9 | 17 |
| Held-out, 9 | none | 0.67 / 0.44 / 0.53 | 7.2 | 0 |
| Held-out, 9 | kNN stand-in | 0.67 / 0.44 / 0.53 | 7.2 | 0 |
| Held-out, 9 | simulated, good | 0.88 / 0.78 / 0.82 | 5.1 | 13 |
| Held-out, 9 | simulated, noisy | 0.79 / 0.61 / 0.69 | 5.7 | 9 |

Read these with care:
- The **kNN stand-in** (`KnnPrior`, leave-one-out over the 11 dev notes) is the only real model here, and it is
  never confident enough to skip anything. It shows the cascade does no harm with a weak prior, nothing more.
- The **simulated** priors (`scripts/simulate_prior.py`, files in `data/priors/`) are built from the gold codes
  with injected errors: "good" is confident on 90% of gold codes with 10% confident wrong siblings and a 20% chance
  of an unrelated confident code per note; "noisy" is 60% / 30% / 60%. They show what the mechanism does with a
  classifier of known quality, not what yours will do.
- The noisy run shows the main risk: confident wrong siblings (N18.31 instead of N18.4 for CKD, F33.42 instead
  of F33.1 for depression) passed every check and were auto-accepted. Sibling-level errors are what
  `accept_prob` has to be calibrated against.
- These numbers include the multi-document charts; the simulated priors were regenerated when those were added.
- The code-side evidence check was added after a held-out run showed a wrong sibling (E11.3533) getting through,
  so the held-out cascade rows are not fully untouched.

Full table: `outputs/cascade_report.md`; per-chart results and audits in `outputs/<set>_<prior>/`.

## Prompt tuning with GEPA

The Extractor, Navigator and Critic prompts are hand-written. `python -m medcoding_mas tune` tunes each one
separately with [GEPA](https://arxiv.org/abs/2507.19457) through DSPy: the task model answers, a metric scores
the answer and writes feedback in coding terms ("missed E11.22", "chose K35.890, correct is K35.80: right
category, wrong level of detail", "quote not found in the note"), and a reflection model rewrites the prompt
from those failures. Pareto selection keeps prompts that win on different examples.

```bash
pip install dspy                                       # GEPA ships with DSPy 3.x
export MEDCODING_LLM=anthropic MEDCODING_MODEL=<claude-model-id>   # or the AZURE_OPENAI_* variables
python -m medcoding_mas tune --agent all               # light budget; --auto medium|heavy, or --max-metric-calls N
python -m medcoding_mas tune --agent navigator --dev data/notes my_charts/dev --holdout my_charts/test
python -m medcoding_mas tune --agent all --dry-run     # no model: runs the whole loop offline
```

| Agent | Example | Metric (micro P/R/F1) |
|---|---|---|
| Extractor | one chart; the exact message the agent sends | gold codes reached end to end: the findings go through the navigator and guideline engine |
| Navigator | one finding with its closed candidate list | chosen leaf vs the labelled leaf (for a combined code such as I12.9, the label is the part the navigator picks, I10) |
| Critic | one proposed code with its evidence and concern | catching codes that are not in the gold set |

How the result is used:

- Dev charts are GEPA's training and validation set; held-out charts are never shown to it and are scored
  before and after.
- A tuned prompt is **kept only if neither dev nor held-out F1 drops**. Kept prompts go to
  `prompts/tuned/<agent>.json` with their scores, models and a hash of the base prompt; others go to
  `prompts/tuned/rejected/` for reading.
- At run time `MEDCODING_PROMPTS=auto` (default) uses a kept prompt when one exists, `base` ignores them,
  `tuned` requires them. Every agent call records which prompt it used in the audit trail.
- Tuning changes the instructions only. The message format, the JSON contract, grounding and the closed
  candidate list stay in code, so a tuned prompt cannot make an agent return an invented code.
- The task model follows the same environment variables as `llm.py`; DSPy calls it through its own client.
  `MEDCODING_TUNE_LM` and `MEDCODING_REFLECTION_LM` take DSPy model strings to override either model.

**Overfitting warning.** 14 synthetic dev charts are far too few to tune on: GEPA will learn their wording.
Use this repo's notes only to check that the loop works. Real tuning belongs on your own labelled charts, with
a held-out split of a few hundred, inside your own environment. No tuned prompts are committed, because no
model was available when this was built; `outputs/tuning_dryrun/tuning_report.json` is the offline dry run.

## What was verified, and what was not

Verified in the sandbox (no API key was available, so no live model calls were made):

- The whole graph runs end to end in offline mode on all 23 charts (18 single notes, 5 multi-document), with both engines giving identical results.
- 21 tests pass: guideline rules (HTN+CKD, HTN+HF+CKD and sequencing, Excludes1 type 1 vs type 2, uncertain
  diagnosis outpatient vs inpatient, integral symptoms, laterality), assertion detection, grounding, budget guard,
  and the cascade (a confident grounded code skips the Navigator call, a low-probability or ungrounded one does
  not, a short mention cannot carry a more specific code, offline call counting), and multi-document charts
  (reading by trust, per-document tags, physician over triage, nursing-only diagnosis held for review, skipped
  documents route the chart to review).
- The LLM code paths run with a scripted stub model: an invented quote is dropped by grounding, an invented
  code is caught by the closed-world check, and usage is counted.
- GEPA tuning (5 more tests, 26 in all): the prompt registry modes, the per-agent datasets and labels, the
  metrics and their feedback, a full GEPA dry run with DSPy's `DummyLM` (no model), and a run that shows the
  agent sends the tuned prompt and logs it. A real tuning run was not possible without a key.
- The Claude and Azure OpenAI adapters were exercised through the real SDKs against a fake HTTP transport:
  request shape (`output_config.effort`, `fallbacks`, JSON mode) and response parsing are checked. That test
  skips itself when the SDKs are not installed, and they were not installed for the cascade build.

Not verified: accuracy with a real model, prompt quality, latency and real token cost. Those need a key and a
real labelled set (see the evaluation plan in DESIGN.md).

## Offline results (heuristic mode, not an LLM)

| Set | Auto-accepted P / R / F1 | Recall incl. review | Charts auto-finalized (exactly right) |
|---|---|---|---|
| Dev, 14 charts: 11 notes + 3 multi-document (heuristics were tuned on these) | 1.00 / 0.87 / 0.93 | 0.97 | 10 of 14 (10) |
| Held-out, 9 charts: 7 notes + 2 multi-document (written after tuning stopped) | 0.67 / 0.44 / 0.53 | 0.61 | 2 of 9 (1) |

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
  prompts.py       base prompts, tuned-prompt loading (MEDCODING_PROMPTS), save with scores
  tuning/          GEPA tuning: datasets.py (per-agent examples), metrics.py (score + feedback), gepa_tune.py
  prior.py         classifier prior for the cascade: interface, JsonPrior, KnnPrior stand-in, CascadeConfig
  chart.py         multi-document charts: note-type trust policy (placeholder values), reading plan, merging
  agents/
    extractor.py   Evidence Extractor (grounded findings; second-opinion assertion)
    navigator.py   Hierarchy Navigator (index + tabular, closed-world choice, flat vs level-wise descent)
    critic.py      Evidence Critic (targeted LLM review of only the codes rules could not settle)
    arbiter.py     confidence, accept / repair / review / reject, chart-level route
  orchestrator.py  Supervisor graph: python engine and LangGraph engine over the same nodes
  audit.py         append-only JSONL audit trail
  cli.py           run / eval / cascade-report / tune
data/
  index_seed.json  46-entry stand-in for the CDC Alphabetic Index (the sandbox could not download the real one)
  notes/           11 synthetic dev notes + 3 multi-document ED charts (m01-m03), with gold codes
  notes_holdout/   7 synthetic held-out notes + 2 multi-document ED charts (h08, h09)
  priors/          SIMULATED classifier priors for the cascade report (built from gold codes, not a model)
scripts/
  simulate_prior.py  writes the simulated priors
docs/              architecture diagrams, overview and detailed (Mermaid source + PNG)
outputs/           results, audit trails and eval reports from the runs above
prompts/tuned/     kept tuned prompts (none committed yet)
tests/test_core.py, tests/test_tuning.py
```

## Known limits

- `data/index_seed.json` is a tiny hand-entered stand-in. Load the full CDC `icd10cm_index_YYYY.xml` (and the
  Table of Drugs and External Causes index) for real use.
- The integral-symptom map in `guidelines.py` is illustrative; unmapped symptom+diagnosis pairs are routed to
  review rather than dropped.
- Guideline citations point to OGCR sections for a reviewer; check them against the guideline year you code to.
- ICD-10-CM only. ICD-10-PCS and CPT would be separate navigators over their own code systems.
