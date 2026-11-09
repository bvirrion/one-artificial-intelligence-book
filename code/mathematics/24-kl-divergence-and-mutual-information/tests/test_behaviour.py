"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import math
import sys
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


JEN = load("s03_jensen")
FITS = load("s05_two_fits")
GAU = load("s06_gaussians")
LAGS = load("s09_lags")
INS = load("s11_in_sample")
HELD = load("s12_held_out")


def test_kl_identities():
    rng = np.random.default_rng(1)
    for _ in range(50):
        p, q = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
        ce, h = -(p * np.log2(q)).sum(), -(p * np.log2(p)).sum()
        assert JEN.kl(p, q) == pytest.approx(ce - h)
        assert JEN.kl(p, q) >= 0
    assert JEN.kl(p, p) == pytest.approx(0.0, abs=1e-12)


def test_gibbs_with_subnormalised_r():
    rng = np.random.default_rng(2)
    for _ in range(50):
        p = rng.dirichlet(np.ones(6))
        r = rng.dirichlet(np.ones(6)) * rng.uniform(0.2, 1.0)
        assert (p * np.log(p / r)).sum() >= 0


def test_library_directions():
    import torch
    import torch.nn.functional as F
    from scipy.stats import entropy
    p, q = np.array([0.5, 0.5]), np.array([0.9, 0.1])
    assert entropy(p, q, base=2) == pytest.approx(JEN.kl(p, q))
    swapped = F.kl_div(torch.tensor(np.log(p)), torch.tensor(q), reduction="sum").item() / math.log(2)
    assert swapped == pytest.approx(JEN.kl(q, p))
    right = F.kl_div(torch.tensor(np.log(q)), torch.tensor(p), reduction="sum").item() / math.log(2)
    assert right == pytest.approx(JEN.kl(p, q))
    mean = F.kl_div(torch.tensor(np.log(q)), torch.tensor(p), reduction="mean").item() / math.log(2)
    assert mean == pytest.approx(JEN.kl(p, q) / 2)


def test_support_mismatch_is_infinite_one_way():
    p, q = np.array([0.7, 0.2, 0.1]), np.array([0.8, 0.2, 0.0])
    assert math.isinf(JEN.kl(p, q)) and math.isfinite(JEN.kl(q, p))


def test_forward_fit_matches_moments_and_reverse_picks_a_peak():
    mu, sigma, _ = FITS.fit("forward", [0.5, 0.0])
    assert mu == pytest.approx(0.0, abs=1e-3) and sigma == pytest.approx(math.sqrt(0.36 + 4), abs=1e-3)
    mu, sigma, value = FITS.fit("reverse", [0.5, 0.0])
    assert mu == pytest.approx(2.0, abs=0.01) and value == pytest.approx(math.log(2), abs=0.01)
    mu, _, _ = FITS.fit("reverse", [-0.5, 0.0])
    assert mu == pytest.approx(-2.0, abs=0.01)


def test_gaussian_closed_form():
    assert GAU.kl_gauss(0, 1, 1, 1) == pytest.approx(0.5)
    assert GAU.kl_gauss(0, 1, 0, 2) == pytest.approx(math.log(2) + 1 / 8 - 0.5)


def test_mutual_information_properties():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 4, 200_000)
    assert LAGS.mutual_information(a, a, 4) == pytest.approx(2.0, abs=0.01)
    b = rng.integers(0, 4, 200_000)
    assert LAGS.mutual_information(a, b, 4) < 9 / (2 * 200_000 * math.log(2)) * 3
    assert LAGS.mutual_information(a, b, 4) == pytest.approx(LAGS.mutual_information(b, a, 4))


def test_mutant_bias_without_baseline_would_claim_information():
    rng = np.random.default_rng(4)
    values = [LAGS.mutual_information(rng.integers(0, 26, 1_000), rng.integers(0, 26, 1_000), 26) for _ in range(10)]
    assert min(values) > 0.3


def test_lag_one_equals_entropy_step():
    ids, _, vocab = LAGS.corpus_ids()
    text = LAGS.CORPUS.read_text(encoding="utf8").lower()[:300_000]
    h1, h2 = INS.block_entropy(text, 1), INS.block_entropy(text, 2)
    assert LAGS.mutual_information(ids[:-1], ids[1:], len(vocab)) == pytest.approx(2 * h1 - h2, abs=1e-4)


def test_held_out_beats_nothing_and_turns():
    full = LAGS.CORPUS.read_text(encoding="utf8").lower()
    train, test = full[:100_000], full[300_000:310_000]
    k = len(set(full))
    scores = [HELD.held_out_bits(train, test, back, k) for back in range(6)]
    assert scores[1] < scores[0] and int(np.argmin(scores)) in (2, 3)
    assert scores[5] > min(scores)
