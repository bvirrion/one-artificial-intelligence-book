"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
sys.path.insert(0, str(HERE / "exercises"))


def run_until(step, stop, edits=()):
    src = (STEPS / step).read_text(encoding="utf8")
    for old, new in edits:
        assert old in src
        src = src.replace(old, new)
    ns: dict = {}
    exec(src.split(stop)[0], ns)  # noqa: S102
    return ns


def test_pmi_of_independent_words_is_zero():
    from shared import pmi_cells

    C = sp.csr_matrix(np.array([[4.0, 2.0], [2.0, 1.0]]))
    assert np.allclose(pmi_cells(C)[2], 0.0)


def test_ppmi_clips_only_the_negative():
    from shared import ppmi

    C = sp.csr_matrix(np.array([[10.0, 1.0], [1.0, 10.0]]))
    P = ppmi(C).toarray()
    assert P[0, 0] > 0 and P[0, 1] == 0.0


def loss_at_zero(sign_bug: bool) -> float:
    ns = run_until("s05_sgns_batch.py", "before = sgns_loss")
    with torch.no_grad():
        ns["word"].weight.zero_()
        ns["context"].weight.zero_()
    if not sign_bug:
        return ns["sgns_loss"](ns["centre"], ns["positive"], ns["negatives"]).item()
    F, w = ns["F"], ns["word"](ns["centre"])
    return -(F.logsigmoid((w * ns["context"](ns["positive"])).sum(-1)) * 2).sum().item()


def test_loss_with_all_scores_zero_is_six_ln_2():
    assert loss_at_zero(False) == pytest.approx(6 * np.log(2))


def test_a_loss_forgetting_the_negatives_fails_that_value():
    assert loss_at_zero(True) != pytest.approx(6 * np.log(2))


def test_one_step_helps_the_real_pair():
    ns = run_until("s05_sgns_batch.py", 'print(f"score of the true pair')
    assert ns["after"].item() < ns["before"].item()


def space():
    """A hand-made space where the offset is exact, and b stays nearest to the raw query."""
    words = ["atom", "atoms", "cell", "cells", "other"]
    X = np.array([[1, 0, 0.0], [1, 0.2, 0], [0, 1, 0], [0, 1, 0.2], [0.5, 0.5, -1]])
    return words, X / np.linalg.norm(X, axis=1, keepdims=True)


def test_exclusion_changes_the_answer():
    import shared

    words, X = space()
    index = {w: i for i, w in enumerate(words)}
    saved = shared.index, shared.vocab
    shared.index, shared.vocab = index, words
    try:
        scores = shared.offset(X, "atom", "atoms", "cell")
        assert shared.top(scores) == "cell"
        assert shared.top(scores, ("atom", "atoms", "cell")) == "cells"
    finally:
        shared.index, shared.vocab = saved


def test_training_lowers_the_loss_and_rate_1_explodes(capsys):
    edits = [("256, 40_000, 0.05", "256, 800, 0.05"), ("report=10_000", "report=400")]
    ns = run_until("s06_sgns_train.py", "for name in", edits)
    assert ns["word"].weight.isfinite().all()
    out = capsys.readouterr().out
    losses = [float(x) for x in re.findall(r"loss per pair ([\d.]+)", out)]
    assert losses[-1] < losses[0] < 4.3
    ns = run_until("s08_too_fast.py", "NOT THERE")
    assert "loss inf" in capsys.readouterr().out


def test_subsampling_keeps_the_rule():
    ns = run_until("s07_subsample.py", "for w in (")
    f = ns["freq"]
    p = np.minimum(1.0, np.sqrt(1e-3 / f))
    assert p[ns["index"]["the"]] == pytest.approx(0.106, abs=0.002)
    assert p[ns["index"]["acid"]] == 1.0
    assert 0.5 < len(ns["kept"]) / len(ns["ids"]) < 0.9
