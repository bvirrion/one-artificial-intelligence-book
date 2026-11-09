"""The chapter's methods, each with the mutant its test must catch. Every table here is exact and takes milliseconds."""
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
OPTIMISTIC_VI = ("        Q = R + P @ V\n        top", "        Q = R + alpha * np.log(P @ np.exp(V / alpha))\n        top")
MEAN_INFERENCE = ("Q = R + alpha * logsumexp(joint, 2)", "Q = R + P @ V")
NO_SHIFT = ("top = Q.max(1) if stable else 0.0", "top = 0.0")
NO_NORMALISE = ("sum(1))\n        policies.append(np.exp((Q - V[:, None]) / alpha))",
                "sum(1))\n        policies.append(np.exp(Q / alpha))")
NO_SLIP = ("risky = slip if r == 1", "risky = 0.0 if r == 1")
HARD_V = ("        V = alpha * logsumexp(Q / alpha, 1)\n        Qs.append(Q)", "        V = Q.max(1)\n        Qs.append(Q)")


def load(step, edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def ice_path(ns):
    """The policy that always moves right, on the icy grid, with its true expected return over 10 steps."""
    P, R, start, _ = ns["grid"](slip=0.3)
    right = np.zeros((len(P), 4))
    right[:, 1] = 1.0
    return ns["evaluate"](P, R, [right] * 10, start)


def test_counting_equals_soft_value_iteration():
    ns = load("s03_soft_vi.py")
    P, R, start, _ = ns["grid"]()
    sequences, returns = ns["paths"](P, R, start, 6)
    V, policies = ns["soft_vi"](P, R, 6, 1.0)
    assert np.allclose(ns["first_move"](sequences, returns), policies[0][start], atol=1e-12)
    assert np.isclose(V[start], np.log(np.exp(returns).sum()))
    assert sorted(np.unique(returns)) == [-6, -5, -4] and (returns == -4).sum() == 16


def test_policies_are_normalised():
    for edits, normalised in (((), True), ((NO_NORMALISE,), False)):
        ns = load("s08_fixed.py", edits)
        P, R, _, _ = ns["grid"](slip=0.3)
        for pi in ns["soft_vi"](P, R, 10, 0.3)[1]:
            assert np.allclose(pi.sum(1), 1.0) == normalised


def test_stable_log_sum_exp_at_a_tiny_temperature():
    for edits, finite in (((), True), ((NO_SHIFT,), False)):
        ns = load("s05_underflow.py", edits)
        P, R, start, _ = ns["grid"]()
        with np.errstate(all="ignore"):
            V, policies = ns["soft_vi"](P, R, 6, 0.001)
        assert np.isfinite(V[start]) == finite
        if finite:
            assert abs(V[start] + 4) < 0.01 and policies[0][start].argmax() == 1


def test_the_ice_slips():
    assert np.isclose(ice_path(load("s08_fixed.py")), 0.343 * -4 + 0.657 * -10)
    assert np.isclose(ice_path(load("s08_fixed.py", [NO_SLIP])), -4)


def test_inference_on_a_dry_grid_is_soft_value_iteration():
    ns = load("s08_fixed.py")
    P, R, start, _ = ns["grid"]()
    V1, pol1, dyn = ns["inference"](P, R, 10, 0.5)
    V2, pol2 = ns["soft_vi"](P, R, 10, 0.5)
    assert np.allclose(V1, V2) and all(np.allclose(a, b) for a, b in zip(pol1, pol2, strict=True))
    assert np.allclose(dyn[0], P)


def test_exact_inference_is_optimistic_and_its_mean_mutant_is_not():
    for edits, expected, believed in (((), -7.942, -3.275), ((MEAN_INFERENCE,), -6.0, None)):
        ns = load("s08_fixed.py", edits)
        P, R, start, _ = ns["grid"](slip=0.3)
        V, policies, _ = ns["inference"](P, R, 10, 0.1)
        assert abs(ns["evaluate"](P, R, policies, start) - expected) < 1e-3
        if believed is not None:  # better than the best achievable, -6: the signature of optimism
            assert abs(V[start] - believed) < 1e-3 and V[start] > ns["optimal"](P, R, 10)[start]


def test_fixed_dynamics_takes_the_detour():
    for edits, expected in (((), -6.0), ((OPTIMISTIC_VI,), -7.942)):
        ns = load("s08_fixed.py", edits)
        P, R, start, _ = ns["grid"](slip=0.3)
        _, policies = ns["soft_vi"](P, R, 10, 0.1)
        assert abs(ns["evaluate"](P, R, policies, start) - expected) < 1e-3
    assert abs(ns["optimal"](P, R, 10)[start] + 6) < 1e-12


def test_sac_target_is_the_soft_backup():
    for edits, equal in (((), True), ((HARD_V,), False)):
        ns = load("s09_sac.py", edits)
        P, R, _, _ = ns["grid"](slip=0.3)
        Qs, Vs = ns["soft_backup_tables"](P, R, 10, 0.3)
        pi = np.exp((Qs[1] - Vs[1][:, None]) / 0.3)
        with np.errstate(divide="ignore", invalid="ignore"):
            sac = np.nansum(pi * (Qs[1] - 0.3 * np.log(pi)), 1)
        soft = 0.3 * ns["logsumexp"](Qs[1] / 0.3, 1)
        assert np.allclose(sac, soft) == equal
