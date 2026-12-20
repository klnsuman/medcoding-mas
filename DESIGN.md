# Design: a smarter multi-agent ICD-10-CM coder

## 1. Starting point and what goes wrong with it

A common LLM coding design is the **Actor–Critic–Arbiter debate**: an Actor proposes codes from classifier
candidates, a Critic challenges them using guideline retrieval and sends reasons back, they loop for a few rounds,
and an Arbiter settles disagreements with "when in doubt, exclude". It works, but it has six structural weaknesses:

| Weakness | Why it hurts |
|---|---|
| Codes are free text from the model | Invalid, header (non-billable) or invented codes have to be caught after the fact |
| Evidence is a rationale, not a pointer | An auditor cannot click from a code to the exact words that justify it; hallucinated support looks the same as real support |
| Guideline rules are enforced by an LLM reading retrieved text | Deterministic rules (Excludes1, combination codes, uncertain dx in outpatient) are applied non-deterministically |
| Debate rounds re-argue the whole chart | Cost grows with rounds × codes, even when only one code is in doubt; Actor and Critic share the same blind spots |
| "When in doubt, exclude" | Recall is lost silently; a code nobody is sure about disappears instead of reaching a coder |
| One confidence for everything | No calibrated per-code score, so there is no principled auto-finalize gate |

## 2. The design in one picture

One pass per chart, top to bottom. The Arbiter decides each code separately; only after that is the whole chart
routed to auto-finalize or human review. Every code, including review and rejected ones, ends up in the output
and the audit trail. Source: [docs/architecture.mmd](docs/architecture.mmd), image: [docs/architecture.png](docs/architecture.png).
For a deep dive (extraction outputs, the four rule groups, when the Critic is skipped, the audit store), see the
detailed view: [docs/architecture-detailed.png](docs/architecture-detailed.png), source [docs/architecture-detailed.mmd](docs/architecture-detailed.mmd).

```mermaid
flowchart TD
  N[Chart<br/>one or more documents,<br/>each with a note type] --> X[Evidence Extractor<br/>per document, in parallel<br/>grounded spans + assertion]
  N --> K[Classifier prior, optional<br/>top-k codes + probability]
  X --> S[Supervisor<br/>merge across documents,<br/>assertion policy, cascade gate,<br/>fan-out]
  K --> S
  subgraph P [Parallel hierarchy navigation]
    V[Hierarchy Navigator × N<br/>one per finding]
  end
  S -->|other findings +<br/>prior top-k| V
  S -->|cascade: confident<br/>and grounded| G
  V --> G[Guideline Engine<br/>combine + check, deterministic]
  G --> C[Evidence Critic<br/>only codes the rules<br/>could not settle]
  C --> A{{Arbiter<br/>decides per code}}
  A -->|Repair<br/>max 2 rounds| V
  A -->|Accept| F[Finalize<br/>sequence codes,<br/>route the chart]
  A -->|Review| F
  A -->|Reject<br/>rule + citation| O
  F --> O[Output<br/>result.json + audit JSONL<br/>all codes with evidence,<br/>path, rules, confidence]
  F -->|all accepted| AF([Auto-finalize])
  F -->|any in review, or a<br/>document skipped| HR([Human review])

  classDef agent fill:#e8f0fe,stroke:#3b6fd4,color:#111
  classDef rules fill:#eef7ee,stroke:#3c8c4a,color:#111
  classDef arb fill:#fff4dc,stroke:#c98a12,color:#111,stroke-width:2px
  classDef out fill:#f3f3f3,stroke:#666,color:#111
  class X,S,V,C agent
  class K rules
  class G,F rules
  class A arb
  class N,O,AF,HR out
```

## 3. Agents and why each one makes the system smarter

| Agent | LLM? | Does | Smarter because |
|---|---|---|---|
| **Evidence Extractor** | yes (effort medium) | Lists every codeable statement with a *verbatim* quote, a normalised concept, assertion (present / negated / uncertain / historical / family), laterality, episode of care | Every quote is **grounded** to a character span; quotes that are not in the note are dropped (hallucination guard). A rule-based NegEx pass gives a second opinion on assertion; disagreement lowers confidence |
| **Supervisor** | no | Applies assertion policy before any spend (negated: skip; uncertain in outpatient/ED: skip, OGCR IV.H), fans out one Navigator per finding in parallel, holds the per-chart budget | Orchestrator–worker pattern: parallel, isolated contexts per finding; effort scales with the chart, not with a fixed number of rounds |
| **Hierarchy Navigator** | yes (effort low) | Alphabetic Index entry point + BM25 over the tabular list, then picks a billable leaf. Small subtrees (≤40 leaves) in one flat call; big ones category → child → leaf | **Closed world**: the model can only choose codes that exist, so invalid or header codes are impossible by construction. Defaults to the "unspecified" child when the note lacks detail, and flags it |
| **Guideline Engine** | no | Combination conventions (HTN+CKD→I12, HTN+HF→I11, HTN+HF+CKD→I13, DM+CKD→E1x.22, no Z79.4 with type 1, drop unspecified siblings) and checks (billable, grounded, negated, family vs patient, history vs current, uncertain by setting, laterality, 7th character, integral symptoms, Excludes1 pairs, redundant parents, "use additional code" hints), each with a rule id and OGCR citation; first-listed sequencing using the tabular "code first" / "use additional" notes | Rules that are deterministic are run as code: same input, same answer, testable, cheap. Tabular instructional notes are **parsed from the code set itself**, so they update when the code set updates |
| **Evidence Critic** | yes (effort high) | One batched call reviewing only codes with warnings or low confidence: support / reject / more_specific + hint | Targeted review instead of N debate rounds over the whole chart; the critic sees the *specific concern* and the *exact evidence clause* |
| **Classifier prior** (optional) | no (any trained classifier) | Top-k codes with probabilities per note; confident and grounded codes skip the Navigator, the rest become candidates | Turns the agents into an exception handler; the grounding checks keep a confident but wrong classifier from coding what the note does not say |
| **Arbiter** | no | Per-code confidence; accept, repair (typed hint back to the Navigator), review (human queue) or reject (rule + citation); chart-level auto-finalize gate | **"When in doubt, route"**: uncertain codes go to a coder instead of vanishing, so recall is kept while auto-finalized charts stay precise |

The audit trail records every step: finding spans, navigator candidates and choice, rules fired, critic verdicts,
arbiter decisions per round, token use. See `outputs/dev/n07_mdd_gad_history.audit.jsonl` for a repair in action:
"Colon cancer in father" first lands on C18.9, the engine blocks it (family history must be Z80–Z84), the Arbiter
sends it back with the hint "family history of", and it lands on Z80.0.

## 4. Seven design choices, with the reasoning

1. **Ground, don't justify.** A code is only as good as the span behind it. Spans make audit trivial, make
   hallucinated evidence detectable, and give you a training signal later (span-level supervision).
2. **Navigate the hierarchy like a coder.** Index → Tabular → leaf mirrors how certified coders work and matches
   recent research (tree search over ICD in Boyle et al.; Analyze-Locate-Assign-Verify in "Code Like Humans").
   Closed-world choices remove a whole error class.
3. **Rules as code, LLM for judgment.** Excludes1, combination categories and setting-specific uncertain-diagnosis
   rules are not matters of opinion. Running them deterministically before any critic halves what the LLM has to
   judge and makes regressions testable on every guideline update (each October).
4. **Targeted critique, typed repair.** The critic gets one concern per code; a failed check returns a typed fix
   (`renavigate` with a hint and an excluded code, or `drop` with a citation), not prose to re-argue.
5. **Route, don't exclude.** The Arbiter's thresholds are set from a calibration curve so that auto-accepted codes
   meet a precision target; everything else goes to review. Chart-level auto-finalize = every code accepted.
6. **Spend in proportion to ambiguity.** Negated and outpatient-uncertain findings cost nothing; flat subtrees cost
   one small call; only deep, ambiguous subtrees cost a descent; only unsettled codes reach the high-effort critic;
   a per-chart budget caps the worst case and routes the chart to review when hit.
7. **Pluggable model, same graph.** Claude or Azure OpenAI behind one `complete_json` interface; the same node
   functions run in plain Python or as a LangGraph `StateGraph`, and the two engines are tested to agree.

### Multi-document charts

An ED account holds a varying number of documents of different note types. The chart is a list of documents
(`doc_id`, `note_type`, `text`); a single note is the one-document case and behaves exactly as before.

- The Supervisor reads documents **most trusted first** (a configurable note-type trust map; the shipped values
  are placeholders) up to `max_documents`, and the Extractor runs on each document in parallel. Every finding
  keeps its `doc_id` and `note_type`, so the audit trail shows where each code's evidence came from.
- Findings for the same condition in different documents are **merged** (equal or contained content words,
  same laterality), keeping the most trusted note type's version. A disagreement (physician "No pneumonia" vs
  triage "pneumonia per family") is resolved the same way and logged.
- A diagnosis found **only** in low-trust documents (nursing, triage) is not auto-accepted: a
  `NON_PROVIDER_SOURCE` warning sends it to the Critic and review (OGCR I.B.14).
- **Skipped documents** (over the limit, or the budget ran out mid-chart) route the chart to human review, so a
  long chart can never be auto-finalized on a partial read.

On the five synthetic multi-document ED charts, joining the documents into one text ("before") auto-accepted a
nursing-only hypertension and missed a physician-documented asthma exacerbation; per-document handling fixes
both (multi-document F1: dev 0.73 to 0.80, held-out 0.00 to 0.40) for about one extra extractor call per
document. Five charts is a smoke test, not an evaluation: real charts with up to dozens of note types need
the merge rule and the trust map checked against coders' decisions.

## 5. Cost model (per chart, LLM mode)

`calls ≈ 1 (extract) + Σ findings × (1 flat | 2–4 level-wise) + ≤1 (critic) + repairs`

For a typical ED chart with 5 codeable findings: about 1 + 5×1.3 + 1 ≈ 8–9 calls, most of them short, low-effort
navigator calls with a static system prompt that caches well. A debate design with 5 rounds over the whole chart
spends 10+ long calls whether or not anything is in doubt.

Further levers (not built): a cheaper model for Navigator workers (for example Claude Haiku or Sonnet, if quality
holds on the eval); a **hybrid** short-circuit where an exact Index hit with a decisive margin skips the LLM.
The classifier cascade below is built.

**Classifier cascade (built).** A trained multi-label model (for example a Mamba/attention classifier) plugs in
as a prior (`prior.py`: a `predict(note, k)` interface, or a JSON file of its predictions). It turns the agent
layer into an exception handler:

- *Trusted shortcut.* A prior code skips the Navigator when (1) its probability >= `accept_prob`, (2) it is in
  the finding's own closed candidate list, and (3) evidence >= `min_evidence` in **both** directions: the
  Navigator's score (the code explains the finding) and a code-side support score (the sentence documents what
  the code claims). The second check exists because "Diabetes follow-up" is fully explained by E11.22 but does
  not document its CKD. Codes and findings are matched globally, best evidence first, each used once. The
  shortcut skips only the Navigator: Guideline Engine, Critic, Arbiter and audit still apply.
- *Hint.* Other findings go to the Navigator with the prior's top-k as extra candidates, but only those with
  some evidence for that finding (`candidate_evidence`); adding every prior code to every shortlist widened the
  shortlists across categories and cost more level-wise calls in a first version.
- *Disagreement.* If the Navigator picks something else while a confident prior code fit the finding, a
  `PRIOR_DISAGREE` warning sends the code to the Critic.
- *No evidence, no code.* A confident prior code with no grounded finding is reported in
  `result.prior.unsupported` and never coded.

Measured offline (`outputs/cascade_report.md`; model calls are counted from the branches the LLM path would
take, not measured with a model):

| Set | Prior | Auto-accepted F1 | Model calls / chart |
|---|---|---|---|
| Dev, 14 | none / kNN stand-in / simulated good / simulated noisy | 0.93 / 0.93 / 0.97 / 0.90 | 8.0 / 8.0 / 5.9 / 5.9 |
| Held-out, 9 | none / kNN stand-in / simulated good / simulated noisy | 0.53 / 0.53 / 0.82 / 0.69 | 7.2 / 7.2 / 5.1 / 5.7 |

With a good classifier about a quarter to a third of the calls go away, mostly Navigator calls. The kNN
stand-in, the only real model in the repo, is never confident enough to fire. The simulated priors are built
from gold codes with injected errors, so they bound the mechanism, not your classifier. The noisy run shows the
failure mode to calibrate against: a confident wrong **sibling** (N18.31 for N18.4, F33.42 for F33.1) passes
grounding because the note does mention the condition. Choose `accept_prob` from the classifier's reliability curve for a target
precision on the codes it would auto-accept, and track the review load it creates. The code-side support check
was added after a held-out run showed a wrong sibling (E11.3533) slipping through, so the held-out cascade rows
are not fully untouched.

## 6. Tradeoffs

| Choice | Gain | Cost / risk |
|---|---|---|
| Closed-world navigation | No invalid codes; small prompts | Retrieval recall caps accuracy: if the right leaf is not a candidate, the model cannot choose it. Mitigate with the full Index, inclusion terms, classifier priors |
| Deterministic rules | Reproducible, testable, cheap | Rule coverage is finite; rules need maintenance each FY; edge cases (Excludes1 exceptions for unrelated conditions) need a review path, which is why some checks warn rather than block |
| Grounding with exact spans | Audit, hallucination guard | Long-range evidence (diagnosis stated once, qualifier stated elsewhere) needs multi-span findings; the schema supports lists of finding ids but the extractor prompt must ask for it |
| Route instead of exclude | Recall preserved | Review load is a cost; it must be measured and tuned against the precision target |
| Per-finding parallel workers | Latency, isolation | Cross-finding reasoning (combination codes) has to happen after fan-in, hence the guideline engine and critic stage |
| Two engines (python / LangGraph) | Portability, easy testing | Two code paths to keep in sync; mitigated by sharing node functions and a parity test |

## 7. Evaluation plan

**Data.** Public: MIMIC-IV ICD-10 codes (credentialed PhysioNet access) for code-level metrics; MDACE
(evidence spans on MIMIC notes) to score grounding; synthetic notes for rule regression tests. Private data only
inside the employer's own environment.

**Metrics.**
- Code level: micro and macro F1, rare-code F1 (codes seen < N times), exact chart match.
- Operations: auto-finalize rate at a fixed precision target (for example ≥95% exact charts), review load
  (codes and charts per 100), first-listed accuracy, cost and latency per chart.
- Evidence: span precision/recall against MDACE; share of codes with ≥1 grounded span (should be 100%).
- Calibration: reliability curve and ECE of the Arbiter's confidence; fit isotonic regression on a dev split, then
  set `accept_threshold` from the curve; consider conformal prediction for the chart-level gate.

**Ablations.** Remove one piece at a time: no grounding, no closed world (free-text codes), no guideline engine
(LLM critic only), debate rounds instead of targeted critic, exclude instead of route. Report F1, review load and
cost for each, so every agent earns its place.

**Prompt tuning (GEPA).** Each agent prompt is tuned on its own with GEPA (`python -m medcoding_mas tune`), so a
gain or loss can be traced to one agent. The metric for each agent returns a score and written feedback: what
was missed, what was extra, which child was chosen over which and why, which quote was not in the note. GEPA's
reflection model reads that feedback, which is what lets it learn coding rules (episode of care, laterality,
"unspecified" defaults) from a few dozen examples instead of thousands of rollouts. Guard rails: the held-out
split is never shown to GEPA, a tuned prompt is kept only if neither dev nor held-out F1 drops, and tuning
changes instructions only, so grounding and the closed candidate list still hold. With 14 synthetic dev charts
GEPA will mostly memorise their wording; tune on a few hundred real labelled charts per agent and re-check on a
held-out month before switching a prompt on. Re-tune when the model, the code set or the documentation mix changes.

**Process.** Freeze heuristics and prompts before scoring a held-out split (this repo's own dev vs held-out gap
shows why); add every production miss as a regression note; rerun rule tests on each guideline release.

## 8. Results so far (offline heuristic mode, no LLM)

| Set | P / R / F1 (auto-accepted) | Recall incl. review | Auto-finalized (exact) |
|---|---|---|---|
| Dev, 11 synthetic notes + 3 multi-document charts, tuned on | 1.00 / 0.87 / 0.93 | 0.97 | 10/14 (10) |
| Held-out, 7 synthetic notes + 2 multi-document charts | 0.67 / 0.44 / 0.53 | 0.61 | 2/9 (1) |

These numbers validate the plumbing (grounding, rules, repair, routing, sequencing, audit), not accuracy. The
held-out errors fall into four groups, all on the heuristic side:
- missed concepts with no stand-in Index entry: sepsis (A41.9), GERD (K21.9), contact with knife (W26.0XXA);
- lost specificity: "cigarettes" dropped, so F17.200 instead of F17.210; "BMI 32" read as Z68.45;
- care-plan phrases coded as conditions: "exercise counseling" (Z71.82), "insulin adjustment" (Z46.81);
- correct codes held in review because the margin was thin (E03.9, E78.5, S61.211A), which costs review time
  but not accuracy.
The two held-out multi-document charts add the same kinds of error: "cigarettes" dropped again (F17.200), and
"Migraine without aura, not intractable" landing on the status-migrainosus sibling G43.001 (held in review);
shortness of breath with the asthma exacerbation went to review because the integral-symptom map does not list it.
Each group is a job for the LLM extractor and navigator plus the full Index, which is the next thing to measure.

## 9. What an interviewer will push on

1. **"Why not one big prompt with the whole note?"** One prompt mixes extraction, search over ~74K billable codes
   and rule application; it cannot see the code list, so it invents or truncates codes. Splitting by job gives each
   step a small, checkable contract and lets you put deterministic code where the task is deterministic.
2. **"Isn't multi-agent just more cost?"** Only if agents debate. Here agents are workers with narrow inputs; cost
   scales with findings and ambiguity, and the budget makes the worst case explicit. Measure cost per *completed*
   chart, including the human review you avoided.
3. **"How do you know confidence means anything?"** It does not until calibrated. The plan is isotonic calibration
   on held-out data and choosing the threshold for a precision target, then monitoring drift.
4. **"What if retrieval misses the right code?"** That is the main ceiling of closed-world designs. Mitigations:
   full Index plus inclusion terms, classifier top-k as candidates, the critic's `more_specific` hint triggering a
   re-search, and logging "no candidate fit" as a review reason.
5. **"How do you handle guideline updates?"** Tabular notes are parsed from the code-set package each FY; rules
   live in one module with ids and citations; the regression suite reruns on update.
6. **"Why not let the LLM apply Excludes1?"** Because it is a lookup. The LLM is used where judgment is needed:
   is this symptom integral, is this detail documented, which child fits the evidence.
7. **"How do you prevent prompt injection from note text?"** Notes are data in the user turn, outputs are JSON
   validated against closed lists, codes must exist and be grounded, and no agent has tools that act outside
   the pipeline.
8. **"Where does a human fit?"** The review queue gets the code, the evidence span, the concern and the rule
   citation, so a coder decides in seconds; their decisions become labelled data for calibration and prompts.
9. **"How would you scale to millions of charts?"** Batch APIs for non-urgent work, prompt caching of static
   system prompts, a cheaper model for navigator workers if the eval holds, and the classifier cascade so most
   codes never reach an agent.
10. **"What did the held-out set teach you?"** Heuristics overfit fast; the dev/held-out split is what keeps the
    reported numbers honest.
11. **"A chart has many notes of different types. Which one do you trust?"** Read each document separately so
    every finding knows its source, merge the same condition across documents, let the most trusted note type
    win a conflict, never auto-accept a diagnosis only a nurse or triage note states, and send the chart to
    review if any document went unread. The trust order is configuration, owned by the coding team.

12. **"How do you tune three agent prompts without them fighting each other?"** One agent at a time, each against
    its own metric, with the others fixed; then an end-to-end eval on the held-out split before switching any
    prompt on. GEPA's written feedback per example (not just a score) is what makes small labelled sets usable,
    and the keep rule (no drop on dev or held-out) stops a prompt that only learned the dev notes.

## 10. References (public)

- Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (orchestrator–worker, parallel subagents, effort scaling)
- LangChain, [langgraph-supervisor](https://github.com/langchain-ai/langgraph-supervisor-py)
- [Code Like Humans: A Multi-Agent Solution for Medical Coding](https://arxiv.org/abs/2509.05378) (evidence extractor → index navigator → tabular validator → code reconciler; evaluated on MDACE)
- [Exploring LLM Multi-Agents for ICD Coding](https://arxiv.org/abs/2406.15363) (MAC: patient, physician, coder, reviewer, adjuster agents)
- [Automated clinical coding using off-the-shelf large language models](https://arxiv.org/abs/2310.06552) (tree search over the ICD hierarchy)
- [Large language models are good medical coders, if provided with tools](https://arxiv.org/abs/2407.12849) (Retrieve-Rank)
- [Hybrid-Code v2: neuro-symbolic verification for ICD-10 coding](https://arxiv.org/abs/2512.23743)
- Agrawal et al., [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457) (ICLR 2026); implemented as `dspy.GEPA`
- CDC/NCHS ICD-10-CM files and the ICD-10-CM Official Guidelines for Coding and Reporting (public domain)
