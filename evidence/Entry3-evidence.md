# Diary Entry 3: evidence (Task 26, readmission risk)

This file holds the measured facts only. The reasoning and the reflection are for **you** to write. Places that need
your judgement are marked **YOUR CALL**.

- **Measured:** 16 Dec 2026, branch `kb-1.1`, package 0.3.0. rdflib 7.6.0, pyshacl 0.40.2, MLflow 3.17.2 (server and
  Postgres in the LUbuntu VM; runs recorded from the Windows repo through an SSH tunnel).
- **Not yet on GitHub:** the branch and the tags are local until they are pushed. The CI-run links in section 3 are
  filled in after the push.

## 1. Knowledge: the three competency questions (tasks 1 and 3)

Decided 8 Dec (`docs/knowledge/competency-questions-draft.md`); run as SPARQL tests in `make kg-check`.

| | Question | Expected | Observed (release 1.1) |
|---|---|---|---|
| CQ-A (own) | Eligible discharges with a diabetes code with a renal complication, and their 30-day readmission rate | 1,798; 17.4 % | 1,798; 17.4 % |
| CQ-B | Which diabetes codes record a renal complication? | 250.40 to 250.43 | 250.40, 250.41, 250.42, 250.43 |
| CQ-C | Which medication columns are sulfonylureas (combinations included)? | 10 columns | the same 10 |

Every expected answer was re-checked a second way, with pandas and no readmit code (all agreed; 99,343 eligible
discharges, 11.4 % readmitted overall).

**Schema:** codes (`rd:Code`, `rd:notation`) → 3-digit category (`skos:broader`) → ICD-9-CM chapter; codes →
analytic group (`rd:inGroup`, Strack et al. 2014); diabetes codes (`rd:DiabetesCode`) carry `rd:complication`,
`rd:type1`, `rd:uncontrolled`; medications (`rd:Medication`) → class (`rd:memberOf`, a combination belongs to two).
Stable identifiers: `https://ari3217.example/readmit#code/<ICD-9>`, `#med/<column>`, `#class/<name>`.
**Decision:** ADR 0003 (`docs/decisions/0003-knowledge-layer.md`), option 3: the notebook's knowledge base packaged as
a release. (The spec calls this ADR 0001; in this repo 0001 and 0002 were already taken.)

## 2. Releases and fingerprints (tasks 3 and 6)

Fingerprint = SHA-256 of the store's triples as sorted N-Triples. Each build is done twice and must match.

| Release | Tag | Commit | Triples | Store sha256 |
|---|---|---|---|---|
| 1.0 | `kb-v1.0` | `5396121` | 5,705 | `090445722f5484932f68613b0a8b09a2441ad3b0fa1b230c33049f1282ad2c54` |
| 1.1 | `kb-v1.1` (after the merge) | `ae50813` | 5,720 | `f1b5f3bee2a64cb65ffd1afb33ba8ac4fd4f60aa2b343d20a94661c2f42f5ce6` |

Both are built from the same raw file, `diabetic_data.csv`, sha256 `0689e7ec031237dc…`.

**Rollback (task 6):** with `kb-1.1` checked out, `git checkout kb-v1.0 -- knowledge src/readmit`, then
`readmit-kg check`:

```
knowledge 1.0 OK: 5705 triples, sha256 090445722f548493, SHACL as accepted, 3 competency questions pass, same fingerprint on a second build
```

This is the fingerprint in the `kb-v1.0` tag message. `git checkout HEAD -- knowledge src/readmit` then gives
"knowledge 1.1 OK … f1b5f3bee2a64cb6" again.

Nothing else had to be rebuilt: the model reads no names, and readmit has no index or embeddings built from the
knowledge.

## 3. Validation: the faulty change and the fix (task 4)

**The shapes:**
- the notebook's own shapes (`readmit/kb.py`): code format, one category, one group, one chapter, the diabetes
  digits, and a class for every medication. Two of these are accepted violations: examide and citoglipton have no
  class.
- new in 1.1, the release's own shapes (`knowledge/shapes.ttl`): every analytic group and every medication class
  has exactly one readable name. These names are needed for the nurse's call script.

| Commit | What it did | `readmit-kg check` | CI run |
|---|---|---|---|
| `ce810ca` | names for Strack's seven groups and the six classes; release recorded as 1.1 | **FAILED**, exit 1: `SHACL: 2 x analytic group has no single readable name` | to fill in after the push |
| `ae50813` | also names `diabetes` and `other` (kb.py adds these two outside Strack's list) | **OK**: 5,720 triples, sha256 `f1b5f3bee2a64cb6` | to fill in after the push |

The fault was caught by the shape, not by the fingerprint: the faulty commit recorded its own fingerprint, so only
SHACL failed.

**Tests:** both of these are caught by tests, and all 47 tests pass:
- a missing group name;
- a class with two names.

**What could still pass (for your reflection):** a wrong name is still one name. For example, "insulin" labelled
"sulfonylurea" passes the shape, and only a person or a competency question would catch it. The same goes for a
wrong drug class on a medication that has one: CQ-C catches it for sulfonylureas, but not for the other classes.

## 4. Contribution on the frozen holdout (task 5)

`make kg-contribution`, commit `b6c8be6` (clean tree). The settings, identical for every run:
- the same training patients (new patients before order 0.70);
- LightGBM parameters from the config, seed 3217;
- the frozen holdout: 10,781 discharges of new patients from order 0.85, sha256 `86c7d8ac388e6f54`, the same as the
  gate's;
- capacity: 25 calls per 195 discharges, so 1,382 calls on the holdout;
- metric: precision at capacity (the gate's), plus AUPRC;
- knowledge release 1.1.

| Pair | Variant | Features | AUPRC | ROC-AUC | Precision at capacity | MLflow run |
|---|---|---|---|---|---|---|
| At discharge (available when the call list is made) | baseline: at discharge | 16 | 0.153 | 0.637 | 0.165 | `2b4d1288b65d4abaa0d9758b7385ca01` |
| | knowledge-informed: + medication classes | 31 | 0.153 | 0.638 | 0.171 | `86d79419bf2a4260854f3290955e4a1d` |
| After coding (not available at discharge) | baseline: + raw codes | 43 | 0.145 | 0.624 | 0.175 | `f345683d25da4ac890797faac1e5dd77` |
| | knowledge-informed: + chapters, groups, complications | 58 | 0.164 | 0.649 | 0.174 | `698138208a11405d900464d2438d3280` |

Knowledge minus baseline, as a 95 % patient-level bootstrap interval (1,000 resamples):

| Pair | AUPRC | Precision at capacity |
|---|---|---|
| At discharge | −0.004 to +0.005 | −0.003 to +0.017 |
| After coding | **+0.007 to +0.033** | −0.019 to +0.019 |

- **At discharge, the knowledge does not clearly help:** both intervals include zero. This matches the notebook's
  validation ablation (+0.003) and the champion rule, which kept "at discharge".
- **After coding, the knowledge clearly beats the raw codes on AUPRC**, with an interval above zero. It does not on
  precision at capacity, which is the gate's metric. Coding is finished after discharge, so this pair cannot be used
  for the call list.
- **YOUR CALL:** ADR 0003 says to reopen the decision "if a later ablation shows that the knowledge base clearly
  helps the model".
  - The after-coding result does show that, on AUPRC.
  - But it uses data the call list does not have, and it is not on the gate's metric.
  - Does that reopen the decision, or not? Say why.
- One extra run, `d2d6ef1b…`, is marked FAILED with a "superseded" tag: the Windows console could not print
  MLflow's link, so it never closed. Its numbers are the same as `2b4d1288…`.

## 5. When the knowledge changes, what is rebuilt (for your reflection)

- **Rebuilt and retested by `make kg-check`:** the store, its fingerprint (twice), both sets of shapes, and the
  three competency questions.
- **Retrained:** the model, only if a feature-set change uses the new knowledge. Release 1.1 changes names only,
  which no feature reads.
- **Restored together:** the knowledge files, `src/readmit` and `release.yaml` (one `git checkout <tag>`).
- **Not affected:** there is no index or embedding built from the knowledge. The call script (Entry 4) will read the
  names, so it will need re-recording when a release changes them.

## Still to do (needs a push, then your OK on GitHub)

1. Push `main` (task 3 commit) and the tag `kb-v1.0`.
2. Push branch `kb-1.1` in two steps, so that each commit gets its own CI run: first `ce810ca` (expected red), then
   the rest of the branch (green at its tip). Both links go in section 3.
3. Open the pull request `kb-1.1` → `main`, merge it, then tag the merge `kb-v1.1` with the fingerprint above.
