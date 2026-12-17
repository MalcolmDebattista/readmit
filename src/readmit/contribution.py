"""What the knowledge layer adds to the model (Diary Entry 3, task 5).

The same training patients, parameters, seed and frozen holdout as `readmit-train`; only the features differ:

    baseline            "at discharge": what the EHR holds when the discharge is recorded
    knowledge-informed  "at discharge + medication classes (KB)": the same, plus drug classes from the knowledge
                        layer (memberOf). The medication columns exist at discharge, so this uses only knowledge
                        available when the call list is made.

A second pair, after diagnosis coding (raw ICD-9 codes vs the knowledge's chapters, groups and complications), is
reported as well, but coding is finished after discharge, so it is not available when the nurse's list is made.

Each variant is one MLflow run (tag diary_entry=3, comparison=<pair>), with the knowledge release and its
fingerprint, the holdout fingerprint and the git commit. The difference is a patient-level bootstrap on the holdout.

    readmit-contribution            (make kg-contribution; MLFLOW_TRACKING_URI=none prints without recording)
"""
import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sklearn.metrics import average_precision_score

from readmit.config import load_config, setup_logging
from readmit.features import ladder
from readmit.kg import RELEASE, build_store, fingerprint, read_yaml
from readmit.model import boot_weights, evaluate, fit, holdout_fingerprint, precision_at_k, split
from readmit.train import git_state, load_all

logger = logging.getLogger(__name__)

PAIRS = {"at discharge": ("at discharge", "at discharge + medication classes (KB)"),
         "after coding": ("after coding + raw codes", "after coding + knowledge base")}
REPORT = Path("reports/kg_contribution.json")


def paired_difference(y, p_base, p_kb, pids, k, n, seed):
    """Knowledge minus baseline on the same holdout rows, with a patient-level bootstrap interval (2.5 to 97.5 %)."""
    diffs = {"AUPRC": [], "precision@capacity": []}
    for w in boot_weights(pids, n, seed):
        diffs["AUPRC"].append(average_precision_score(y, p_kb, sample_weight=w)
                              - average_precision_score(y, p_base, sample_weight=w))
        idx = np.repeat(np.arange(len(y)), w)
        diffs["precision@capacity"].append(precision_at_k(y[idx], p_kb[idx], k)[0]
                                           - precision_at_k(y[idx], p_base[idx], k)[0])
    return {m: {"low": float(np.percentile(d, 2.5)), "high": float(np.percentile(d, 97.5))} for m, d in diffs.items()}


def compare(config):
    df, X, *_ = load_all(config)
    m = split(df, config["train_end_q"], config["valid_end_q"])
    tr, te = m["train"], m["test"]
    y_te, pids = df.y[te].values, df.pid[te].values
    call_share = config["calls_per_week"] / config["discharges_per_week"]
    k = int(round(call_share * len(y_te)))
    params = dict(config["lgb_params"], random_state=config["seed"], n_jobs=config["n_jobs"])
    sets = ladder(X)
    # the frozen holdout: same patients, order and labels as the gate (the champion's features are the baseline's)
    holdout_sha = holdout_fingerprint(df, X, te, sets["at discharge"])
    if holdout_sha != config["holdout_sha256"]:
        raise SystemExit(f"Not the frozen holdout: {holdout_sha[:16]} vs {config['holdout_sha256'][:16]}")

    release = read_yaml(RELEASE)
    kg_sha = fingerprint(build_store(df, release["version"]))
    if kg_sha != release["store_sha256"]:
        raise SystemExit(f"The knowledge is not release {release['version']}: run make kg-check")

    rows, out = [], {"holdout_sha256": holdout_sha, "holdout_rows": int(te.sum()), "calls_at_capacity": k,
                     "kg_release": release["version"], "kg_sha256": kg_sha, "pairs": {}}
    for pair, (base, kb) in PAIRS.items():
        scores = {}
        for name in (base, kb):
            np.random.seed(config["seed"])
            model = fit(X, df.y, sets[name], tr, params)
            scores[name] = model.predict_proba(X.loc[te, sets[name]])[:, 1]
            row = evaluate(name, y_te, scores[name], call_share)
            row.update(pair=pair, role="baseline" if name == base else "knowledge-informed",
                       features=len(sets[name]))
            rows.append(row)
        diff = paired_difference(y_te, scores[base], scores[kb], pids, k, config["gate_boot"], config["seed"])
        out["pairs"][pair] = {"baseline": base, "knowledge": kb, "difference_interval": diff,
                              "available_at_discharge": pair == "at discharge"}
    out["rows"] = rows
    return out


def record(config, out):
    import mlflow
    commit, dirty = git_state()
    git = {"git_commit": commit, "git_dirty": dirty}
    for row in out["rows"]:
        pair = out["pairs"][row["pair"]]
        with mlflow.start_run(run_name=f"E3 {row['pair']}: {row['role']}") as run:
            mlflow.set_tags({"diary_entry": "3", "comparison": row["pair"], "role": row["role"],
                             "feature_set": row["model"], "holdout_sha256": out["holdout_sha256"],
                             "holdout_frozen": "true", "kg_release": out["kg_release"], "kg_sha256": out["kg_sha256"],
                             "available_at_discharge": str(pair["available_at_discharge"]).lower(), **git})
            mlflow.log_params({"seed": config["seed"], "train_end_q": config["train_end_q"],
                               "valid_end_q": config["valid_end_q"], "calls_per_week": config["calls_per_week"],
                               "discharges_per_week": config["discharges_per_week"], "n_features": row["features"],
                               "holdout_rows": out["holdout_rows"], "calls_at_capacity": out["calls_at_capacity"],
                               "bootstrap": config["gate_boot"],
                               **{f"lgb_{k}": v for k, v in config["lgb_params"].items()}})
            mlflow.log_metrics({"holdout_auprc": row["AUPRC"], "holdout_roc_auc": row["ROC-AUC"],
                                "holdout_precision_at_capacity": row["precision@capacity"],
                                "holdout_recall_at_capacity": row["recall@capacity"]})
            if row["role"] == "knowledge-informed":
                d = pair["difference_interval"]
                mlflow.log_metrics({"diff_auprc_low": d["AUPRC"]["low"], "diff_auprc_high": d["AUPRC"]["high"],
                                    "diff_precision_low": d["precision@capacity"]["low"],
                                    "diff_precision_high": d["precision@capacity"]["high"]})
            row["mlflow_run_id"] = run.info.run_id


def main(argv=None):
    argparse.ArgumentParser(prog="readmit-contribution", description=__doc__.split("\n\n")[0]).parse_args(argv)
    load_dotenv()
    setup_logging()
    config = load_config()
    out = compare(config)
    uri = os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    if uri.lower() != "none":
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(config["mlflow"]["experiment"])
        record(config, out)
    else:
        logger.warning("Tracking is off: the comparison is not recorded")
    out["git_commit"], out["git_dirty"] = git_state()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"holdout {out['holdout_rows']} discharges (sha256 {out['holdout_sha256'][:16]}), "
          f"{out['calls_at_capacity']} calls; knowledge {out['kg_release']} ({out['kg_sha256'][:16]})")
    for row in out["rows"]:
        print(f"  {row['pair']:13} {row['role']:19} AUPRC {row['AUPRC']:.3f}  ROC-AUC {row['ROC-AUC']:.3f}  "
              f"precision@capacity {row['precision@capacity']:.3f}  {row.get('mlflow_run_id', '')}")
    for pair, p in out["pairs"].items():
        d = p["difference_interval"]
        print(f"  {pair}: knowledge minus baseline, 95 % interval: AUPRC {d['AUPRC']['low']:+.3f} to "
              f"{d['AUPRC']['high']:+.3f}; precision@capacity {d['precision@capacity']['low']:+.3f} to "
              f"{d['precision@capacity']['high']:+.3f}")
    print(f"written to {REPORT}")
    return 0
