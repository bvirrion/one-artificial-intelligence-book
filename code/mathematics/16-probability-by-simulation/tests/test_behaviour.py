"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth16_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_dice_frequencies():
    m = load_path("s01_dice")
    assert m.counts.sum() == 100_000
    assert np.abs(m.counts / 100_000 - 1 / 6).max() < 0.005


def test_event_is_a_boolean_array():
    m = load_path("s02_events")
    assert m.seven.dtype == bool
    assert m.seven.mean() == pytest.approx(1 / 6, abs=0.005)
    assert len(m.wanted) == 6


def test_birthdays():
    m = load_path("s04_birthdays")
    assert m.exact(23) == pytest.approx(0.5073, abs=1e-4)
    assert m.exact(22) < 0.5 < m.exact(23)
    assert m.simulated(23, 20_000) == pytest.approx(0.507, abs=0.02)


def test_birthday_sort_mutant_finds_too_few():
    bad = mutated("s04_birthdays", "np.sort(rng.integers(365, size=(rooms, people)), axis=1)",
                  "rng.integers(365, size=(rooms, people))")
    assert bad["simulated"](23, 20_000) < 0.2


def test_inclusion_exclusion():
    m = load_path("s05_complement")
    assert (m.A | m.B).mean() == pytest.approx(m.A.mean() + m.B.mean() - (m.A & m.B).mean())
    assert (m.A | m.B).mean() == pytest.approx(11 / 36, abs=0.002)


def test_conditioning_is_keeping_rows():
    m = load_path("s06_condition")
    assert m.A[m.B].mean() == pytest.approx((m.A & m.B).mean() / m.B.mean())
    assert m.A[m.B].mean() == pytest.approx(1 / 6, abs=0.002)


def test_reversed_differs():
    m = load_path("s07_reversed")
    assert m.B[m.A].mean() == pytest.approx(1 / 3, abs=0.01)
    assert m.A[m.B].mean() == pytest.approx(2 / 3, abs=0.01)


def test_children():
    m = load_path("s08_children")
    assert m.both[m.elder | m.younger].mean() == pytest.approx(1 / 3, abs=0.01)
    assert m.both[m.elder].mean() == pytest.approx(1 / 2, abs=0.01)


def test_doors_depend_on_the_host():
    m = load_path("s09_doors")
    assert (m.pick != m.car).mean() == pytest.approx(2 / 3, abs=0.01)
    assert (m.pick != m.car)[m.goat_shown].mean() == pytest.approx(1 / 2, abs=0.01)


def test_xor_passes_pairs_and_fails_the_triple():
    m = load_path("s10_independent")
    assert (m.x & m.z).mean() == pytest.approx(0.25, abs=0.002)
    assert (m.x & m.y & m.z).sum() == 0


def test_reseeding_repeats():
    m = load_path("s11_reseed")
    assert len(set(m.rolls)) == 1


def test_one_seed_copies_and_spawn_differs():
    m = load_path("s12_workers")
    assert len(set(m.same)) == 1
    assert len(set(m.spawned)) == 4


def test_seed_mutant_changes_nothing_about_copies():
    bad = mutated("s12_workers", "np.random.default_rng(42)) for _ in range(4)",
                  "np.random.default_rng(i)) for i in range(4)")
    assert len(set(bad["same"])) == 4


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_empty_condition_gives_nan():
    m = load_path("s13_empty")
    assert m.all_sixes.sum() == 0
    assert np.isnan(m.first_even[m.all_sixes].mean())


def test_conditional_independence():
    m = load_path("s14_conditional")
    a, b = m.one[m.fire], m.two[m.fire]
    assert (a & b).mean() == pytest.approx(a.mean() * b.mean(), abs=0.005)
    assert (m.one & m.two).mean() > 2 * m.one.mean() * m.two.mean()


def test_total_probability():
    m = load_path("s15_stages")
    assert m.red.mean() == pytest.approx(0.62, abs=0.002)
    assert (m.red & m.second).mean() == pytest.approx(0.482, abs=0.002)
