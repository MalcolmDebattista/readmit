# Competency questions for readmit's knowledge layer (Session 7, task 1)

Task 1 asks for three competency questions, each with its expected answer worked out from the data, **at least one
your own**. The notebook's CQ1-CQ3 are lookups ("which chapter is a code in?"). Below, each one is turned into a
question with one checkable answer.

- **Computed:** 25 Nov 2026, from the raw data (SHA-256 `0689e7ec…`).
- **Scope:** the 99,343 eligible discharges (deaths and hospice excluded; 30-day readmission rate 11.4 %), unless a
  question says otherwise.

## The final three (decided 8 Dec 2026)

| # | Question | Expected answer |
|---|---|---|
| CQ-A (my own) | How many eligible discharges carry a diabetes code with a **renal complication** in any of the three diagnosis positions, and how often are they readmitted within 30 days? | **1,798**; **17.4 %** (overall 11.4 %) |
| CQ-B (notebook CQ2) | Which diabetes codes record a renal complication? | **250.40, 250.41, 250.42, 250.43** |
| CQ-C (notebook CQ3) | Which medication columns are sulfonylureas (combinations included)? | **10** (listed in part A) |

**Why my own question:** renal patients are a clearly higher-risk group (17.4 % readmitted against 11.4 % overall),
so a nurse would want to find them first.

### Second check (8 Dec 2026)

Each answer was re-counted by a route that does not use `kb.py` (no `norm_icd9`, no `MED_CLASS`):

| Answer | Second route | Result |
|---|---|---|
| 99,343 eligible, 11.4 % | death / hospice ids found by text search ("expired", "hospice") in `IDs_mapping.csv`: 11, 13, 14, 19, 20, 21 | **agrees** |
| CQ-A: 1,798, 17.4 % | raw diagnosis strings starting `250.4`, pandas count | **agrees** |
| CQ-B: four codes | distinct raw values starting `250.4` in the data: `250.4`, `250.41`, `250.42`, `250.43` (`250.4` is `250.40` with the zero lost) | **agrees** with the data |
| CQ-C: 10 columns | medication columns matched by drug-name stem (gli-, gly-, tol-, chlorprop-, acetohex-) | **agrees** |

Not checked a second way: that a 4th digit of 4 *means* "renal". That comes from the ICD-9 code list, which was not
re-read here. **YOUR CALL:** check it against the official ICD-9-CM tabular list if you want it fully confirmed.

## A. The notebook's questions, made checkable

| # | Question | Expected answer | How it was worked out |
|---|---|---|---|
| CQ1 | Which ICD-9 chapter and Strack analytic group is heart failure (category **428**) in? | chapter **circulatory**, group **circulatory** | ICD-9 range 390-459 is the circulatory chapter; Strack et al. Table 2 puts 390-459 in "circulatory" |
| CQ1b | How many distinct primary-diagnosis codes of eligible discharges fall in the circulatory chapter? | **56** of 715 | count over `code_1` after `norm_icd9` |
| CQ2 | Which diabetes codes record a **renal** complication? | **250.40, 250.41, 250.42, 250.43** | 4th digit 4 = renal; 5th digit = type and control |
| CQ3 | Which medication columns are **sulfonylureas** (combinations included)? | **10**: acetohexamide, chlorpropamide, glimepiride, glimepiride-pioglitazone, glipizide, glipizide-metformin, glyburide, glyburide-metformin, tolazamide, tolbutamide | `MED_CLASS` in `kb.py` (from the notebook) |

## B. Candidates for your own question (pick one, or write your own)

**Chosen as my own question (8 Dec 2026): the renal complication question (first row below).**

These use the knowledge to say something the raw columns cannot say alone. The numbers are given so that you can
judge whether a question is worth asking.

| Candidate | Expected answer | Why a nurse might ask it |
|---|---|---|
| How many eligible discharges carry a diabetes code with a **renal complication** in any of the three diagnosis positions, and how often are they readmitted? | **1,798** discharges; **17.4 %** readmitted within 30 days (against 11.4 % overall) | Renal patients are a clear higher-risk group, but only the knowledge (4th digit → complication) finds them |
| How many eligible discharges have **heart failure** (category 428) in any diagnosis position? | **16,912**; **13.5 %** readmitted | Heart failure is a Charlson / Elixhauser comorbidity: this is the first step of E1 |
| How many eligible discharges are on medicines from **two or more therapeutic classes**? | **30,820**; **10.7 %** readmitted | Needs the class of each drug (combinations count for both). Note it is *below* the overall rate: a surprise worth one sentence |
| How many eligible discharges record an **uncontrolled** diabetes code? | **8,254**; **12.4 %** readmitted | Control status is in the 5th digit, invisible without the knowledge |

## C. Fact to keep in mind for the ADR

The champion model ("at discharge") **uses no diagnosis codes**, so the knowledge layer does not change today's
scores. The notebook's ablation found medication classes +0.003 AUPRC and the coded KB +0.009 on validation, none
clearly above zero (spine row "Knowledge base and context"). The layer's value would come from elsewhere:
- monitoring (unmapped codes, SHACL failures after a coding change);
- the nurse's call script (Sessions 10-11);
- questions like the ones above.
