"""lab.behaviour, the tables of ch. 28: suite, grading, flips, the gate and the changelog, on written replies."""
import copy

import pytest
from lab.behaviour import (
    NEW_FAMILIES,
    changelog,
    clause_rates,
    family_scores,
    flip_kinds,
    flip_rate_between,
    new_family_tasks,
    release_gate,
    suite,
)
from lab.runcache import fingerprint
from lab.spec import Spec
from lab.tasks import FAMILIES


def table(items, replies, name="t"):
    rows = [[it.text, it.task.family, it.task.answer, it.excited, r] for it, r in zip(items, replies, strict=True)]
    return {"name": name, "suite": fingerprint([r[:4] for r in rows]), "fingerprint": fingerprint(replies),
            "rows": rows}


@pytest.fixture(scope="module")
def items():
    return suite()


@pytest.fixture(scope="module")
def perfect(items):
    spec = Spec()
    return table(items, [spec.target(it) for it in items], "perfect")


def test_the_suite_has_100_prompts_per_family_and_the_new_families_are_new(items):
    fams = [it.task.family for it in items]
    assert len(items) == 1000 and all(fams.count(f) == 100 for f in (*FAMILIES, *NEW_FAMILIES))
    assert not set(NEW_FAMILIES) & set(FAMILIES)
    for f in NEW_FAMILIES:
        for t in new_family_tasks(f, 20, 3):
            assert t.family == f and t.answer and t.answer in t.prompt.split(maxsplit=2)[-1]


def test_the_spec_targets_score_one_on_every_family_and_clause(perfect):
    assert all(v == 1.0 for v in family_scores(perfect).values())
    assert all(rate == 1.0 for _, rate in clause_rates(perfect).values())


def test_flips_count_changed_replies_and_their_kinds(items, perfect):
    other = copy.deepcopy(perfect)
    other["name"] = "other"
    echo = [i for i, r in enumerate(other["rows"]) if r[1] == "echo"]
    for i in echo[:10]:
        other["rows"][i][4] = "wrong."
    other["rows"][echo[10]][4] = other["rows"][echo[10]][4].removesuffix(".")  # right by C1, fails C4
    flips = flip_rate_between(perfect, other)
    assert flips["echo"] == 0.11 and flips["all"] == 0.011 and flips["add"] == 0.0
    kinds = flip_kinds(perfect, other)["echo"]
    assert kinds == {"lost": 10, "gained": 0, "wrong_to_wrong": 0, "reworded": 1}
    back = flip_kinds(other, perfect)["echo"]
    assert back["gained"] == 10 and back["lost"] == 0
    assert family_scores(other)["echo"] == 0.9


def test_the_gate_passes_itself_and_blocks_a_drop_a_new_suite_and_a_wrong_parent(items, perfect):
    tol = {"family": 0.05, "clause": 0.05}
    assert release_gate(perfect, perfect, tol, flip_limit=0.0, parent=perfect["fingerprint"]).passed
    worse = copy.deepcopy(perfect)
    for r in [r for r in worse["rows"] if r[1] == "plural"][:6]:
        r[4] = "no."
    report = release_gate(perfect, worse, tol)
    assert not report.passed and [c[0] for c in report.checks if not c[-1]] == ["plural"]
    assert release_gate(perfect, worse, {"family": 0.06}).passed
    assert not release_gate(perfect, worse, tol | {"plural": 0.06}, flip_limit=0.005).passed
    assert not release_gate(perfect, perfect, tol, parent="0" * 12).passed
    moved = copy.deepcopy(perfect)
    moved["rows"] = moved["rows"][:-1] + [["Repeat: kelp", "echo", "kelp", False, "kelp."]]
    moved["suite"] = fingerprint([r[:4] for r in moved["rows"]])
    report = release_gate(perfect, moved, tol)
    assert not report.passed and len(report.checks) == 1
    with pytest.raises(ValueError):
        flip_rate_between(perfect, moved)


def test_the_changelog_names_the_family_that_fell_and_one_reply_it_lost(perfect):
    worse = copy.deepcopy(perfect)
    worse["name"] = "v2"
    row = next(r for r in worse["rows"] if r[1] == "compare")
    row[4] = "[0]"
    lines = changelog(perfect, worse)
    assert any(line.startswith("compare") and "-0.01" in line for line in lines)
    assert any(line.startswith("  lost in compare") and "'[0]'" in line for line in lines)
    assert not any("lost in echo" in line for line in lines)
