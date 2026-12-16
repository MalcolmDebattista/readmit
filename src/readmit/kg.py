"""readmit's knowledge layer as a release (Diary Entry 3, task 3).

The knowledge base of kb.py (ICD-9 chapters, Strack groups, diabetes complications, medication classes) is built
from the raw data by `build_store`, carries a version of its own (knowledge/release.yaml), and is fingerprinted:
the SHA-256 of its triples, sorted, so the same data and code always give the same fingerprint.

    readmit-kg build   write the store to knowledge/build/readmit-kb.nt and print its fingerprint
    readmit-kg check   build twice, compare with the release, run SHACL and the competency questions (make kg-check)
    readmit-kg cq      print each competency question's answer next to the expected one
"""
import argparse
import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml
from rdflib import OWL, RDFS, Graph, Literal
from rdflib.namespace import SKOS

from readmit.config import load_config, raw_dir, setup_logging
from readmit.data import code_tables, read_id_tables, read_raw_csv
from readmit.kb import RD, add_codes, all_codes, build_kb, shacl_violations

logger = logging.getLogger(__name__)

KNOWLEDGE = Path("knowledge")
RELEASE = KNOWLEDGE / "release.yaml"
QUESTIONS = KNOWLEDGE / "competency_questions.yaml"
STORE = KNOWLEDGE / "build" / "readmit-kb.nt"
# SHACL messages that are known and accepted in this release: two medication columns have no class we can place
# with confidence (examide, citoglipton). Every other violation fails the check.
ACCEPTED = {"medication has no therapeutic class": 2}


def read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_discharges(raw: Path, target: str = "<30") -> pd.DataFrame:
    """Every encounter with its normalised codes, plus `eligible` (not death or hospice) and `y` (readmitted)."""
    t = code_tables(read_id_tables(raw / "IDs_mapping.csv"))
    df = add_codes(read_raw_csv(raw / "diabetic_data.csv"))
    df["eligible"] = ~df.discharge_disposition_id.isin(t["DEATH_IDS"] + t["HOSPICE_IDS"])
    df["y"] = (df.readmitted == target).astype(int)
    return df


def build_store(df: pd.DataFrame, version: str) -> Graph:
    """The knowledge base for every code in the data (as training builds it), stamped with the release version."""
    g = build_kb(all_codes(df))
    g.add((RD.knowledge, OWL.versionInfo, Literal(version)))
    g.add((RD.knowledge, RDFS.label, Literal("readmit knowledge layer")))
    return g


def canonical(g: Graph) -> str:
    """N-Triples, one triple per line, sorted: the same graph always gives the same text (no blank nodes here)."""
    return "\n".join(sorted(line for line in g.serialize(format="nt").splitlines() if line.strip())) + "\n"


def fingerprint(g: Graph) -> str:
    return hashlib.sha256(canonical(g).encode("utf-8")).hexdigest()


def answer(g: Graph, df: pd.DataFrame, cq: dict):
    rows = g.query(cq["sparql"], initNs={"rd": RD, "skos": SKOS, "rdfs": RDFS})
    found = sorted(str(r[0]) for r in rows)
    if cq["kind"] == "sparql":
        return found
    if cq["kind"] == "sparql+data":
        e = df[df.eligible]
        hit = e[["code_1", "code_2", "code_3"]].isin(found).any(axis=1)
        return {"discharges": int(hit.sum()), "readmitted_pct": round(float(e[hit].y.mean()) * 100, 1)}
    raise ValueError(f"{cq['id']}: unknown kind {cq['kind']!r}")


def same(got, expected) -> bool:
    if isinstance(expected, list):
        return sorted(map(str, got)) == sorted(map(str, expected))
    return got == expected


def check(g: Graph, df: pd.DataFrame, release: dict, questions: list, data_sha: str) -> list:
    """Every reason the store is not release `release['version']`; an empty list means it is."""
    problems = []
    if data_sha != release["data_sha256"]:
        problems.append(f"the raw data changed: sha256 {data_sha[:16]}, release expects {release['data_sha256'][:16]}")
    fp = fingerprint(g)
    if fp != release["store_sha256"]:
        problems.append(f"the store is not release {release['version']}: sha256 {fp[:16]}, "
                        f"release records {release['store_sha256'][:16]}. Changed on purpose? Bump the version in "
                        f"{RELEASE} and record the new fingerprint.")
    if len(g) != release["triples"]:
        problems.append(f"{len(g)} triples, release records {release['triples']}")
    violations = shacl_violations(g)
    for msg, n in violations.items():
        if ACCEPTED.get(msg) != n:
            problems.append(f"SHACL: {n} x {msg}")
    for cq in questions:
        got = answer(g, df, cq)
        if not same(got, cq["expected"]):
            problems.append(f"{cq['id']}: got {got}, expected {cq['expected']}")
    return problems


def main(argv=None) -> int:
    setup_logging()
    p = argparse.ArgumentParser(prog="readmit-kg", description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["build", "check", "cq"])
    args = p.parse_args(argv)

    raw = raw_dir(load_config())
    if not (raw / "diabetic_data.csv").exists():
        print(f"no data in {raw}: run readmit-fetch first", file=sys.stderr)
        return 1
    release, questions = read_yaml(RELEASE), read_yaml(QUESTIONS)["questions"]
    df = load_discharges(raw)
    g = build_store(df, release["version"])

    if args.command == "build":
        STORE.parent.mkdir(parents=True, exist_ok=True)
        STORE.write_text(canonical(g), encoding="utf-8", newline="\n")
        print(f"knowledge {release['version']}: {len(g)} triples, sha256 {fingerprint(g)}")
        print(f"data sha256 {sha256_file(raw / 'diabetic_data.csv')}")
        print(f"written to {STORE}")
        return 0

    if args.command == "cq":
        for cq in questions:
            got = answer(g, df, cq)
            print(f"{cq['id']}{' (own)' if cq.get('own') else ''}: {'PASS' if same(got, cq['expected']) else 'FAIL'}")
            print(f"  got      {got}\n  expected {cq['expected']}")
        return 0

    again = fingerprint(build_store(df, release["version"]))
    problems = [] if again == fingerprint(g) else ["two builds from the same data gave different fingerprints"]
    problems += check(g, df, release, questions, sha256_file(raw / "diabetic_data.csv"))
    if problems:
        print(f"knowledge check FAILED ({len(problems)}):", *problems, sep="\n  - ", file=sys.stderr)
        return 1
    print(f"knowledge {release['version']} OK: {len(g)} triples, sha256 {fingerprint(g)[:16]}, "
          f"SHACL as accepted, {len(questions)} competency questions pass, same fingerprint on a second build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
