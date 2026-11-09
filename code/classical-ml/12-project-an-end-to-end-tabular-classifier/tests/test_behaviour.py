"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


T = load("s01_table")
C = load("s03_contract")
F = load("s06_sentinel")
G = load("s11_one_look")
A = load("s12_acceptance")


def test_generator_is_seeded_and_ordered():
    a, b = T.campaign(4000), T.campaign(4000)
    assert a.equals(b)
    y = a["y"].to_numpy()
    assert y[3200:].mean() > 2 * y[:2800].mean()


def test_contract_refuses_duration_and_accepts_its_own():
    C.check_contract(C.KNOWN_BEFORE_THE_CALL)
    with pytest.raises(ValueError):
        C.check_contract(C.KNOWN_BEFORE_THE_CALL + ["duration"])


def test_flag_removes_the_sentinel():
    table = F.with_flag(T.campaign(2000))
    assert "pdays" not in table
    assert set(table["contacted"].unique()) <= {0, 1}
    assert table.loc[table["contacted"] == 0, "recent"].eq(0).all()


def test_guard_refuses_a_second_look():
    with tempfile.TemporaryDirectory() as tmp:
        stamp = Path(tmp) / "stamp"
        G.open_test_set(stamp, "rows")
        with pytest.raises(SystemExit):
            G.open_test_set(stamp, "rows")
        assert G.open_test_set(stamp, "rows", force=True) == "rows"


def test_acceptance_fails_the_duration_mutant_and_passes_the_final():
    table = F.with_flag(T.campaign(12000))
    final = A.accept(A.FINAL, table)[0]
    mutant = A.accept(A.FINAL + ["duration"], table)[0]
    assert final == []
    assert any("not known" in f for f in mutant)


def test_permuting_only_training_labels_is_the_wrong_check():
    """The mutant of the acceptance test: permuted training labels, true validation labels. Its spread is too wide."""
    table = F.with_flag(T.campaign(12000))
    fit, choose, _ = A.split(table)
    spread = []
    for seed in range(6):
        shuffled = fit.assign(y=np.random.default_rng(seed).permutation(fit["y"].to_numpy()))
        model = A.pipeline(A.FINAL).fit(shuffled[A.FINAL], shuffled["y"])
        spread.append(A.auc(model, choose, A.FINAL))
    assert max(abs(s - 0.5) for s in spread) > 0.03
