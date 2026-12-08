# ADR 0002: The release gate is precision at capacity, at least 15 %, on the frozen holdout

- **Status:** accepted (21 November 2026)
- **Decider:** Malcolm Debattista
- **Applies to:** `readmit-gate` and `make ci` (`config/config.yaml`: `gate_metric`, `gate_threshold`)

## Context

A model version may be released only if it passes one check on data it never saw. The check runs on every push
(`make ci`: lint, tests, data validation, gate).

**The holdout.** New patients first met in the last 15 % of the `encounter_id` order, from order 0.85 on. The data has
no dates, so the order stands in for time. That makes 10,781 eligible discharges, with a base rate of 8.8 %. It is
frozen by SHA-256 `86c7d8ac388e6f5424d54b34d5e3067b2ebd7aff02e833977a5137f0b74c655f`. If the fingerprint changes,
the gate refuses to run (exit 2).

**The operating point.** 25 calls per 195 discharges, so the top 12.8 % (1,382 holdout discharges) are called.

**Candidates.** Each is scored on the holdout, with a 95 % patient-level bootstrap interval (1,000 resamples) and a
baseline. The baseline is the prior-stays rule: call the patients with the most inpatient stays in the past year.

| Metric | Given model | 95 % interval | Prior-stays rule | Chance |
|---|---|---|---|---|
| **Precision at capacity** | **0.165** | 0.146 to 0.185 | 0.127 (0.108 to 0.147) | 0.088 |
| AUPRC | 0.153 | 0.136 to 0.171 | 0.117 (0.104 to 0.132) | 0.088 |
| ROC-AUC | 0.637 | 0.618 to 0.656 | 0.561 (0.542 to 0.581) | 0.5 |

Commit `2bbf4aa`, MLflow run `2462ae6941de47f89389e85640058dcb` (registered as `readmit` version 1).

**What the threshold does to the runs we have:**

| Run | Training window | Precision at capacity | Gate at 0.15 |
|---|---|---|---|
| `2462ae69` | all training patients | 0.165 | pass |
| `2b9fd697` | patients from order 0.35 | 0.159 | pass |
| `7d81cb70` | patients from order 0.50 | 0.145 | **fail** |
| `ee1b73e7` | random 70/30 split (not the holdout) | 0.261 | not gated: it is not scored on the frozen holdout |

## Decision

Gate on **precision at capacity ≥ 0.15** on the frozen holdout.

## Reasons

**Why precision at capacity.** The nurse only ever acts on the top 25 calls a week, so the gate judges only those
calls. The number translates directly into patients reached: at 0.165, about 4 of the 25 weekly calls reach a patient
who is later readmitted; at 0.20 it would be 5, so one more readmitted patient reached each week. A model that ranked
the uncalled patients better but made the top 25 worse should not pass.

**Its limit.** The metric is tied to today's capacity. If capacity changed, for example to 50 calls a week, the gate
should measure precision at the top 50 calls instead, recorded in a new ADR.

**Why 0.15.** A model that is no better than the simple prior-stays rule should not be released. The rule's 95 %
interval reaches 0.147, so a threshold of 0.15 means a released model beats the best the rule plausibly achieves.

**Why not higher.** The given model's own interval runs from 0.146 to 0.185. With a threshold of 0.16, this same
model could fail the gate by chance on a slightly different sample of patients.

## Rejected options

- **AUPRC** averages precision over every list length, including lists of hundreds of calls the nurse never makes.
  It would let through a model with a better average that still gets the top 25 wrong.
- **ROC-AUC** scores the ordering of every patient, including the 87 % who are never called. It would let through a
  model that only ranks the uncalled patients better, which does not help the nurse at all.

## Consequences

- A version whose 25 weekly calls reach readmissions no more often than the prior-stays rule cannot be released.
- With 1,382 called discharges, the interval is about ±2 points. A model 1 point worse than today may pass or fail
  by chance. That is not acceptable on its own. When a new model lands close to the threshold (0.145 to 0.155), it
  is compared with the current champion on the same holdout before any release decision. (Not yet automated: today
  this is a manual check.)
- Changing the threshold needs a new ADR that supersedes this one, written before the new model is scored.
