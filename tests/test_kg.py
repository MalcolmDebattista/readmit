"""The knowledge layer as a release (Diary Entry 3, task 3): fingerprint, competency questions, and faults caught."""
import pytest
from rdflib import Literal

from readmit.kb import RD
from rdflib import RDFS

from readmit.kg import (QUESTIONS, RELEASE, answer, build_store, check, fingerprint, load_discharges, read_yaml,
                       release_violations, same)

from conftest import RAW


@pytest.fixture(scope="module")
def setup():
    if not (RAW / "diabetic_data.csv").exists():
        pytest.skip("diabetic_data.csv not downloaded: run readmit-fetch")
    release, questions = read_yaml(RELEASE), read_yaml(QUESTIONS)["questions"]
    df = load_discharges(RAW)
    return df, release, questions


def test_three_questions_one_own():
    questions = read_yaml(QUESTIONS)["questions"]
    assert len(questions) == 3
    assert sum(bool(q.get("own")) for q in questions) >= 1


def test_store_is_release_and_questions_pass(setup):
    df, release, questions = setup
    g = build_store(df, release["version"])
    assert check(g, df, release, questions, release["data_sha256"]) == []


def test_same_data_same_fingerprint(setup):
    df, release, _ = setup
    assert fingerprint(build_store(df, release["version"])) == fingerprint(build_store(df, release["version"]))


def test_wrong_drug_class_is_caught(setup):
    """A faulty version: glipizide loses its class. CQ-C and the fingerprint must both catch it."""
    df, release, questions = setup
    g = build_store(df, release["version"])
    g.remove((RD["med/glipizide"], RD.memberOf, RD["class/sulfonylurea"]))
    g.add((RD["med/glipizide"], RD.memberOf, RD["class/biguanide"]))
    problems = check(g, df, release, questions, release["data_sha256"])
    assert any(p.startswith("CQ-C") for p in problems)
    assert any("not release" in p for p in problems)


def test_wrong_complication_is_caught(setup):
    """A faulty version: 250.42 recorded as ophthalmic instead of renal. The own question's count must change."""
    df, release, questions = setup
    g = build_store(df, release["version"])
    g.set((RD["code/250.42"], RD.complication, Literal("ophthalmic")))
    own = next(q for q in questions if q.get("own"))
    assert not same(answer(g, df, own), own["expected"])


def test_version_bump_changes_fingerprint(setup):
    df, release, _ = setup
    assert fingerprint(build_store(df, "1.0")) != fingerprint(build_store(df, "1.1"))


def test_every_group_and_class_has_one_name(setup):
    df, release, _ = setup
    assert release_violations(build_store(df, release["version"])) == {}


def test_a_group_without_a_name_is_caught(setup):
    """The fault of the first 1.1 commit (ce810ca): only Strack's groups were named, not diabetes and other."""
    df, release, questions = setup
    g = build_store(df, release["version"])
    g.remove((RD["group/diabetes"], RDFS.label, None))
    g.remove((RD["group/other"], RDFS.label, None))
    assert release_violations(g) == {"analytic group has no single readable name": 2}
    assert "SHACL: 2 x analytic group has no single readable name" in check(g, df, release, questions,
                                                                             release["data_sha256"])


def test_a_class_with_two_names_is_caught(setup):
    df, release, _ = setup
    g = build_store(df, release["version"])
    g.add((RD["class/insulin"], RDFS.label, Literal("insulins")))
    assert release_violations(g) == {"medication class has no single readable name": 1}
