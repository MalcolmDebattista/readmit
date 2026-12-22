# readmit: 30-day readmission risk after discharge (ARI3217 Task 26)

[![ci](https://github.com/MalcolmDebattista/readmit/actions/workflows/ci.yml/badge.svg)](https://github.com/MalcolmDebattista/readmit/actions/workflows/ci.yml)

The Task 26 notebook (Diabetes 130-US hospitals, UCI dataset 296) turned into an installable package, a scoring
service and a monitored deployment. The notebook remains the reference. The package reproduces its numbers exactly
and the build fails if it does not.

## Quick start (fresh copy)

```bash
git clone https://github.com/MalcolmDebattista/readmit && cd readmit
python -m pip install -r requirements.txt          # pinned runtime libraries
python -m pip install --no-deps -e ".[dev]"
python -m pip install -r requirements-dev.txt      # pytest, ruff, pandera, httpx
cp .env.example .env
readmit-fetch          # downloads the UCI zip into data/raw/diabetes130/
readmit-check-data     # input schema + data quirks
readmit-train          # writes models/model.joblib and reports/metrics.json, checks against the notebook
pytest -q
```

On Linux, `make install fetch check-data train test` does the same.

## Package

| Command / module | What it does |
|---|---|
| `readmit-fetch` (`data.py`) | Downloads and unpacks the raw CSV and the ID mapping |
| `readmit-check-data` (`validate.py`) | pandera schema on the raw CSV, plus quirk checks (unknown disposition ids, stays after death) |
| `readmit-train` (`train.py`) | Notebook pipeline: split by time, knowledge base, feature ladder, champion by bootstrap, frozen holdout |
| `kb.py` | ICD-9 knowledge base (rdflib), SHACL code checks, competency queries CQ1–CQ3 |
| `features.py`, `model.py` | Feature builder and model code, unchanged from the notebook |
| `readmit-gate` (`gate.py`) | Quality gate: precision at capacity on the frozen holdout, with a bootstrap interval and the prior-stays rule as baseline |
| `readmit-registry` (`registry.py`) | MLflow registry: register a gated run, move the `champion` alias, attach the model card |
| `readmit-drift` (`drift.py`) | PSI of the score and top inputs, and the model's metric, per 5 % slice of the order |
| `serve.py`, `api.py` | Scoring of raw discharge records; FastAPI `POST /risk`; loads `models:/readmit@champion` |
| `config/config.yaml` | Every notebook constant, plus the numbers the package must reproduce |

## Data traps handled (and tested in `tests/test_traps.py`)

| Trap | Handling |
|---|---|
| Patient history from the future | `prior_enc` counts only earlier encounters (cumcount in encounter order) |
| Label is "<30" only | `y = readmitted == "<30"`; ">30" counts as negative |
| Deaths and hospice | Disposition ids 11, 19, 20, 21 and 13, 14 are not eligible; the API returns `eligible: false` and no score |
| "None" and "?" are values | Read with `keep_default_na=False`; the schema rejects NaN |
| ICD-9 codes stored as floats | `norm_icd9` restores them (e.g. `250.1` vs `250.10`, `V57`); SHACL flags malformed raw codes |
| Stays after death (found here) | 14 encounters of 13 patients after an "Expired" discharge; reported by `readmit-check-data` |

## Service

```bash
make build        # docker image readmit:<version>: code only, no data, no model
make up           # api :8888, Postgres, MLflow :5000 (add --profile monitoring for Prometheus :9090, Grafana :3000)
make register     # train, record the run in MLflow, register it if it passed the gate
make champion V=1 # point the champion alias at version 1 and restart the API (also the rollback)
curl -X POST localhost:8888/risk -H 'Content-Type: application/json' -d @example.json
make load         # replays the holdout discharges against /risk and records latency in reports/load.jsonl
make down
```

Every score is written to Postgres (`risk_scores`) with the model version. `/metrics` exposes request counts,
latency, the score distribution, the `number_inpatient` input distribution and the count of not-eligible requests.
The Grafana dashboard "Readmission risk service" is provisioned automatically.

## Tests

`pytest -q` runs 47 tests: the traps, input values outside the code tables (refused with 422), the model helpers, a check that the package reproduces the notebook's
metrics, a check that serving scores equal training scores, and API tests. Tests that need the data or the trained
model are skipped on a fresh clone until `readmit-fetch` and `readmit-train` have been run.

## Continuous integration

`.github/workflows/ci.yml` runs `make ci` on a fresh GitHub machine for every push and pull request:
fetch the data → ruff → the 47 tests → `readmit-check-data` → `readmit-kg check` → `readmit-gate` (trains, checks the notebook's numbers
and the holdout fingerprint, fails below precision at capacity 0.15) → model tests → `docker build`. If every step passes on `main`, the image is published as
`ghcr.io/malcolmdebattista/readmit:<version>` and `:<version>-<commit>`.

## Diary Entry 2

- Gate decision: `docs/decisions/0002-gate-metric.md`. Model card: `docs/model_card.md`.
- Measured evidence (splits, MLflow runs, registry, rollback, drift): `evidence/Entry2-evidence.md`, `evidence/entry2/`.

## Knowledge layer (Diary Entry 3)

The knowledge base (ICD-9 chapters, Strack groups, diabetes complications, medication classes) is released on its own,
as ADR 0003 decided (option 3).

- `src/readmit/kg.py` builds it from the raw data; `knowledge/release.yaml` holds its version, the data's
  SHA-256 and the store's fingerprint (SHA-256 of the sorted N-Triples).
- `knowledge/competency_questions.yaml`: the three competency questions as SPARQL, with their expected answers.
- `make kg-build` writes `knowledge/build/readmit-kb.nt` (ignored by git). `make kg-check` rebuilds twice, compares
  with the release, runs SHACL and the questions; it is part of `make ci`.
- Releases are git tags `kb-v<version>` whose message records the fingerprint.
- `knowledge/shapes.ttl`: the release's own SHACL shapes, checked next to the notebook's. From 1.1, every analytic
  group and medication class has exactly one readable name (for the nurse's call script).

| Release | Triples | Store sha256 | Change |
|---|---|---|---|
| 1.0 | 5,705 | `090445722f548493…` | the notebook's knowledge base, packaged |
| 1.1 | 5,720 | `f1b5f3bee2a64cb6…` | readable names for the 9 analytic groups and 6 medication classes |

**Restoring a release:** check out the tag's knowledge and code (`git checkout kb-v1.0 -- knowledge src/readmit`),
run `make kg-check`, and compare the fingerprint it prints with the tag message. The model does not read the names,
and there is no index or embedding built from the knowledge, so nothing else has to be rebuilt.

## Data

The data is not in this repository. `readmit-fetch` downloads it from the UCI Machine Learning Repository
(dataset 296, CC BY 4.0). Patient ids are replaced by salted hashes when loaded.
