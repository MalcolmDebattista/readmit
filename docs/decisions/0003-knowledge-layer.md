# ADR 0003: Does readmit need a knowledge layer, and how far should it go?

> The Session 7 notes call this "ADR 0001 for your task". Here it is numbered 0003, because 0002 is the gate
> metric; the notes' own number is only a label. Rename it if you prefer.

- **Status:** accepted (8 Dec 2026)
- **Date:** 2026-11-25
- **Decider:** Malcolm Debattista
- **Applies to:** `src/readmit/kb.py`, the competency questions (`docs/knowledge/competency-questions-draft.md`)

## Context (facts only)

- **What the data holds:** three diagnosis codes per encounter, stored as floats (`250.1` for `250.10`, `38` for
  `038`), with 717 distinct primary-diagnosis strings, and 23 medication columns. Nurses think in chapters,
  conditions and drug classes, not codes.
- **What already exists:** the notebook builds a knowledge base in RDF.
  - 5,703 triples: 915 codes, 881 categories, 19 chapters, 9 analytic groups, 34 diabetes codes, 6 drug classes.
  - SHACL flags 43 malformed raw codes and 2 unclassified drugs.
  - CQ1-CQ3 are answered in SPARQL.
  - It lives in `src/readmit/kb.py`, copied unchanged. It is rebuilt every time the model trains; it has no version
    of its own, no release and no fingerprint.
- **What it does for the model today:** nothing. The champion ("at discharge") uses no codes. Ablation on
  validation: medication classes +0.003 AUPRC, coded KB +0.009, KB over raw codes +0.009. None is clearly above
  zero.
- **What it does elsewhere:**
  - A coding change (ICD-9 → ICD-10) is a knowledge event. Without a crosswalk, SHACL rejects all 665 new codes, and
    primary-chapter PSI rises from 0.02 to 19.8.
  - The nurse's call script (Sessions 10-11) needs readable conditions and drug classes.
  - The competency questions in the draft cannot be answered from the raw columns (e.g. renal complication: 1,798
    discharges, 17.4 % readmitted).
- **The four signs (notes, Section 4.1):** one of the four holds for readmit.
  - **Holds:** the questions use words the data lacks. Nurses ask about a "renal complication" or "sulfonylureas";
    the data only has codes such as `250.41` and one column per drug.
  - **Not counted as holding:** the same thing recorded many times, relationships rows cannot hold, and sources
    naming things differently. The data comes from one source in one coding system (ICD-9).

## Options considered

1. **No knowledge layer:** drop `kb.py`, keep the raw codes.
2. **Lookup tables:** a CSV mapping code → chapter, group and complication, and drug → class. No RDF.
3. **The notebook's KB, packaged as a release (the minimum the six tasks need):**
   - a build function;
   - the competency questions as SPARQL tests;
   - SHACL in CI;
   - a version and tag with a fingerprint.
4. **Option 3, extended for E1:** comorbidity concepts (Charlson or Elixhauser) and an ICD-10 crosswalk (S3).

Why each option wins or falls short:

1. **No knowledge layer:** falls short. Nobody could ask about a renal complication or a drug class, and the
   nurse's call script needs those words.
2. **Lookup tables:** falls short. A CSV has no checks, so bad or unknown codes are not caught (SHACL catches 43
   malformed codes today, and all 665 new codes after a coding change).
3. **The notebook's KB as a release:** wins. It is the cheapest option that works: the KB already exists, and
   packaging it (tests, SHACL in CI, a tag) is small work that gives the nurse's words plus a guard on code changes.
4. **Option 3 extended:** not now. There is no evidence yet that it pays off: the ablation shows +0.009 AUPRC at
   most, none clearly above zero.

## Decision

**Option 3.** Package the notebook's knowledge base as a release: a build function, the three competency questions
as SPARQL tests, SHACL in CI, and a version and tag with a fingerprint. No comorbidity concepts or ICD-10 crosswalk
for now.

## Consequences

- **Owner:** the hospital's coding department owns what the codes mean. readmit only copies a released version of
  their tables into its knowledge base.
- **When the codes change** (for example ICD-9 to ICD-10): SHACL fails in CI, and scoring of discharges with the new
  codes stops. A crosswalk is added as a new knowledge release, and scoring then resumes.
- **What would reopen this decision:** a later ablation showing that the knowledge base clearly helps the model
  (its interval above zero). That would make the case for option 4.

## Review, 17 December 2026 (knowledge 1.1, commit b6c8be6)

- **At discharge:** no proven gain. AUPRC 0.153 → 0.153 (difference −0.004 to +0.005); precision at capacity
  0.165 → 0.171 (−0.003 to +0.017). Both intervals include zero.
- **After coding:** the knowledge clearly helps AUPRC, 0.145 → 0.164 (+0.007 to +0.033). But coding is finished after
  discharge, so the call list cannot use it, and precision at capacity (the gate's metric) shows no difference
  (−0.019 to +0.019).
- **Decision:** unchanged. This only partly meets the trigger above, so it is recorded as the strongest sign so far.
  It would change if the at-discharge interval moved above zero on a later time window.
