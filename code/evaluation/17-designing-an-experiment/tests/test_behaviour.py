"""What ch. 17 relies on, with no long run: CI checks this. The two recipes differ in three
knobs; the split is fixed; one run is a function of its recipe and seed; the plan is the one
registered; and only the report reads the test images."""
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from recipe import NEW, OLD, cost, split, train  # noqa: E402


def test_recipes_differ_in_three_knobs():
    assert sorted(k for k in OLD if OLD[k] != NEW[k]) == ["batch", "epochs", "warmup"]
    assert (cost(OLD), cost(NEW)) == (540, 1400)
    assert cost({**NEW, "epochs": 10}) == 350


def test_split_is_fixed_and_disjoint():
    (x, y), (vx, vy), (tx, ty) = split()
    assert (len(x), len(vx), len(tx)) == (1100, 300, 397)
    assert x.shape[1] == 64 and int(y.max()) == 9
    again = split()
    assert bool((again[1][0] == vx).all()) and bool((again[2][1] == ty).all())


def test_a_run_is_a_function_of_recipe_and_seed():
    cfg = {**NEW, "epochs": 1}
    a, b = train(cfg, seed=3), train(cfg, seed=3)
    assert a == b and 0.3 < a <= 1.0  # one epoch, still inside the 100-step warm-up
    assert abs(300 * a - round(300 * a)) < 1e-4  # a whole number of the 300 images


def test_plan_is_the_registered_one():
    text = (HERE / "steps/plan.json").read_bytes()
    digest = hashlib.sha256(text).hexdigest()[:16]
    assert f'REGISTERED = "{digest}"' in (HERE / "steps/s09_registered.py").read_text()
    assert b'"seeds": [100, 120]' in text and b'"floor": 0.001' in text


def test_only_the_report_reads_the_test_images():
    readers = sorted(p.name for p in (list((HERE / "steps").glob("*.py"))
                                      + list((HERE / "exercises").glob("*.py")))
                     if re.search(r'on="test"', p.read_text()))
    assert readers == ["s10_report.py"]
