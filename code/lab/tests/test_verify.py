"""lab.verify: the paths agree or differ where they should, and the tests on samples keep their promises."""
import numpy as np
import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.verify import (
    cached,
    digest,
    full,
    holm,
    logit_parity,
    next_token_counts,
    padded,
    power,
    samples_needed,
    two_sample_chi2,
)

CFG = GPTConfig(528, 32, 4, 2, 96)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


@pytest.fixture(scope="module")
def texts():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(512, (1, 48), generator=g) for _ in range(3)]


def test_cached_paths_are_within_tolerance_and_padding_is_not(model, texts):
    for path in (cached(model), cached(model, chunk=16)):
        r = logit_parity(full(model), path, texts, 1e-4)
        assert r["within"] and r["positions"] == 3 * 48
    r = logit_parity(full(model), padded(model), texts, 1e-4)
    assert not r["within"]


def test_float16_cache_moves_logits_more_than_float32_rounding(model, texts):
    exact = logit_parity(full(model), cached(model), texts, 0.0)["max"]
    half = logit_parity(full(model), cached(model, kv_dtype=torch.float16), texts, 0.0)["max"]
    assert half > 10 * exact


def test_digest_sees_one_ulp_and_rounding_hides_it():
    x = torch.linspace(-1, 1, 528).reshape(1, 528) + 0.123456
    y = x.clone()
    y[0, 7] = torch.nextafter(y[0, 7], torch.tensor(2.0))
    assert digest(x) == digest(x.clone()) and digest(x) != digest(y)
    assert digest(x, 3) == digest(y, 3)


def test_two_sample_test_keeps_its_false_alarm_rate_and_finds_a_shift():
    p = torch.softmax(3 * torch.randn(528, generator=torch.Generator().manual_seed(2)), 0)
    i, j = p.topk(2).indices.tolist()
    q = p.clone()
    q[i], q[j] = p[i] / 2, p[j] + p[i] / 2  # half the top token's mass moved to the second

    def law(r):
        return lambda n, g: torch.multinomial(r, n, replacement=True, generator=g)

    alarms = sum(two_sample_chi2(next_token_counts(law(p), 2000, seed=s),
                                 next_token_counts(law(p), 2000, seed=500 + s))[2] < 0.05 for s in range(100))
    assert alarms <= 12  # 5 expected; 12 or more has a chance below 1 in 200
    stat, dof, pvalue = two_sample_chi2(next_token_counts(law(p), 5000, 1), next_token_counts(law(q), 5000, 2))
    assert pvalue < 1e-6 and dof > 10


def test_power_grows_with_draws_and_samples_needed_reaches_it():
    p = np.full(10, 0.1)
    q = p.copy()
    q[0], q[1] = 0.13, 0.07
    assert power(p, p, 1000) == pytest.approx(0.01, abs=1e-9)
    assert power(p, q, 100) < power(p, q, 1000) < power(p, q, 10_000)
    n = samples_needed(p, q)
    assert power(p, q, n) >= 0.9 > power(p, q, n - 1)


def test_holm_rejects_in_order_and_stops():
    assert holm([0.001, 0.2, 0.004, 0.03], alpha=0.05) == [True, False, True, False]
    assert holm([0.04, 0.04], alpha=0.05) == [False, False]
