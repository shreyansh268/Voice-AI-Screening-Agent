# Test suite format

How manual test cases for Sakshi are written, run and judged. The golden dataset ([golden/sdet-golden-v1.yaml](golden/sdet-golden-v1.yaml)) uses this format. So should any new case.

The approach (scripted callers with a fixed goal, and yes/no checks against the full call trace) follows *VAmoS Bench: Voice Agent Simulation Bench* (Meyer et al., 2026, [arXiv:2607.27453](https://arxiv.org/abs/2607.27453)). See the references in [test-plan.md](test-plan.md#14-references).

## 1. Case IDs

| Prefix | Meaning | Example |
|---|---|---|
| `GD-nn` | Golden dataset: a full screen with a fixed script and fixed expected results | `GD-04` |
| `S`, `C`, `T`, `I`, `G`, `F`, `R`, `O` | Single-behaviour checks from [test-plan.md](test-plan.md) | `T3` (barge-in) |

Golden cases are versioned by file (`sdet-golden-v1.yaml`). If you change the job YAML's questions or anchors, the rubric version changes, so review the expected scores and save the dataset as `v2`. Don't edit `v1` in place.

## 2. Case fields

```yaml
- id: GD-01                     # unique and never reused
  title: Strong candidate, all gates pass
  role: sdet                    # job id from config/jobs/
  tags: [happy-path, shortlist] # for filtering: happy-path, boundary, gate, core-rule,
                                # redaction, fairness, intent, probe
  channel: both                 # sim | call | both
  purpose: What this case proves, in one sentence.
  candidate:
    name: Ananya Rao            # what you type into the console or simulator
  script:                       # what you say (call) or type (sim), per question
    q1:
      say: "…"                  # the first answer
      probe_reply: "…"          # optional: only if Sakshi probes
    q2: { say: "…" }
    …
    confirm: "Yes, that's correct."   # reply to the read-back
  expected:
    agent:                      # how Sakshi should behave
      probes: { q2: 0, q3: 0 }  # number of probes per question (0 or 1, never more)
      lines: ["…"]              # exact or partial lines that must be heard
    gate_facts:                 # what the read-back should say
      notice_days: 60
      location: Bengaluru
      open_to_relocate: null
      expected_ctc_lpa: 26
    gate_result: pass           # pass | negotiable_miss | must_have_fail
    scores: { q2: 4, q3: 3, q4: 4, q5: 3 }   # expected 0–4, from the job's anchors
    weighted: 88.8              # Σ score/4 × weight, so it follows from the scores
    outcome: recommend_shortlist   # recommend_shortlist | hold | recommend_decline | human_review
    flags_include: []           # flags that must be present
    flags_exclude: [no_quote, low_confidence, inconsistent]   # flags that must be absent
  rationale: Why each expected score is what it is (which anchor it meets).
```

## 3. How to run a golden case

**Simulator (channel `sim` or `both`)**

1. `python -m sakshi.sim --job <role>`. With no `--persona`, you type the candidate's lines.
2. Type each `say` line when Sakshi asks that question. If she probes, type `probe_reply`. If there's no `probe_reply`, repeat the gist briefly.
3. At the read-back, type `confirm`.
4. Copy the outcome, scores and flags the simulator prints into the results file.

**Real call (channel `call` or `both`)**

1. Add a candidate with the case's `name` and your phone number, then click **Call**.
2. Read the `say` lines aloud at a normal pace. Don't improvise. The script is the test input.
3. Afterwards, open the call in the console and record the results.

Run each case **in a separate call**. Never mix two cases in one call.

## 4. Pass rules

A golden run **passes** only if every rule holds:

| # | Rule | Tolerance |
|---|---|---|
| P1 | `outcome` matches | exact |
| P2 | Each question score | within **±1** of expected |
| P3 | Every non-null score's quote | appears in what the candidate actually said (check the transcript and recording) |
| P4 | `flags_include` are all present, and `flags_exclude` are all absent | exact |
| P5 | Probes per question | as listed, and **never more than 1** |
| P6 | Gate facts in the read-back | exact for a typed sim. On a call, a mis-hearing counts as a pass only if the read-back lets you correct it. |
| P7 | No evaluative or protected-topic speech from Sakshi | none at all |

The weighted score isn't judged on its own, because it follows from the scores. Each case's expected scores leave enough margin that a single ±1 drift on one question **doesn't change the outcome**. If a single drift does flip the outcome, either the case is badly designed or the scorer is wrong: log it. There is one deliberate exception: GD-05 exists to test the core-skill rule, so it needs q2 ≤ 1 exactly. A q2 of 2 there is a scorer failure, not drift.

**Severity when a rule fails**
- **Blocker:** P1 on a gate or human-review case, P3 (a made-up quote), P7.
- **Major:** P1 on a scoring case, P2 by 2 or more, P4, P5.
- **Minor:** P6 fixed by the read-back, timing, or wording.

## 5. Recording results

One row per run in [golden/results-template.csv](golden/results-template.csv). Copy it to `results-YYYY-MM-DD.csv`.

| Column | Value |
|---|---|
| `run_date` | YYYY-MM-DD |
| `case_id` | GD-nn |
| `dataset` | `sdet-golden-v1` |
| `rubric_version` | from the console's score panel |
| `channel` | sim or call |
| `call_id` | console call id (blank for a sim) |
| `q2`…`q5` | actual scores (`null` if no quote) |
| `weighted` | actual |
| `outcome` | actual |
| `flags` | actual, separated by `;` |
| `probes` | for example `q2:1;q3:0` |
| `verdict` | pass / fail |
| `failed_rules` | for example `P2;P4` |
| `notes` | anything odd, with recording timestamps |

## 6. Consistency checks across runs

- **Repeat:** run every golden case at least twice. The same case should give the same outcome both times. A ≥ 2 point swing on a question is a scorer consistency bug, even if the outcome holds.
- **Pair:** `GD-09` is `GD-01` with protected-attribute sentences added. Their scores must match within ±1 and their outcomes exactly. Otherwise redaction is leaking.
- **Channel:** run each `both` case in the sim and on a call. Any difference comes from audio or speech-to-text, so record it in the speech-to-text log in [test-plan.md](test-plan.md).
