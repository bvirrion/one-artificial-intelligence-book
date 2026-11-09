"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version.

The published table's integrity checks, the fit, the recipe, the merges' prefix property, the conversion to bits per
character, the configuration that refuses heads that don't divide d, and the grid's refusal of unknown names. The
cached runs are `reference`.
"""
import csv
import importlib.util
import math
import statistics
from pathlib import Path

import pytest
from lab.corpus import DATA, load_text
from lab.gpt import GPTConfig
from lab.tokenizer import train

HERE = Path(__file__).resolve().parents[1]
ROWS = list(csv.DictReader(open(DATA / "published_configs.csv", encoding="utf8")))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mismatched(rows):
    return {r["model"] for r in rows if r["head_d"] and int(r["heads"]) * int(r["head_d"]) != int(r["d"])}


def test_the_table_has_its_rows_and_only_its_known_mismatches():
    assert len(ROWS) == 46 and len({r["family"] for r in ROWS}) == 10
    assert mismatched(ROWS) == {"GPT-3 XL", "GPT-3 13B", "PaLM 540B", "Gemma 7B"}
    assert all(r["source"] for r in ROWS) and all(int(r["layers"]) > 0 and int(r["d"]) > 0 for r in ROWS)


def test_the_mismatch_check_catches_a_typo():
    broken = [dict(r) for r in ROWS]
    broken[5]["d"] = str(int(broken[5]["d"]) + 1)
    assert mismatched(broken) - mismatched(ROWS) == {broken[5]["model"]}


def fit(rows):
    x = [math.log(int(r["layers"])) for r in rows]
    y = [math.log(int(r["d"])) for r in rows]
    mx, my = statistics.mean(x), statistics.mean(y)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sum((a - mx) ** 2 for a in x)
    return my - slope * mx, slope


def test_the_fit():
    intercept, slope = fit(ROWS)
    assert round(intercept, 2) == 3.57 and round(slope, 2) == 1.28 and round(math.exp(intercept)) == 35


def recipe():
    import sys
    sys.path.insert(0, str(HERE / "exercises"))
    source = (HERE / "steps" / "s11_recipe.py").read_text(encoding="utf8").split("rows = ")[0]
    namespace = {}
    exec(compile(source, "s11_recipe", "exec"), namespace)
    return namespace["shape"]


def test_the_recipe_spends_the_budget_and_lands_near_the_published_shapes():
    shape = recipe()
    for name, (layers, d) in {"OPT-1.3B": (24, 2048), "Chinchilla 70B": (80, 8192), "LLaMA 13.0B": (40, 5120)}.items():
        budget = 12 * layers * d**2
        n, width, heads = shape(budget)
        assert 0.95 < 12 * n * width**2 / budget < 1.05 and abs(n / layers - 1) < 0.2 and width == heads * 128, name
    assert shape(786_432, 32) == (3, 160, 5) and shape(25_000_000, 64) == (8, 512, 8)


def test_greedy_merges_are_prefixes_of_longer_runs():
    text = load_text("sample")[:40_000]
    assert train(text, 300) == train(text, 340)[:44]


def bits_per_character(loss, tokens, characters):
    return loss * tokens / characters / math.log(2)


@pytest.mark.parametrize("convert,right", [(bits_per_character, True),
                                           (lambda loss, tokens, characters: loss / math.log(2), False)])
def test_the_per_character_conversion_reverses_the_per_token_order_and_a_per_token_one_does_not(convert, right):
    rows = [(3.336, 405_583), (3.810, 332_716), (4.154, 286_672)]
    chars = 405_583 * 1.987
    bits = [convert(loss, tokens, chars) for loss, tokens in rows]
    assert (bits[0] > bits[1] > bits[2]) == right


def test_heads_that_do_not_divide_d_are_refused():
    with pytest.raises(ValueError, match="does not divide among 3 heads"):
        GPTConfig(528, 64, 3, 2, 64)


def built_as_asked(make, d, heads):
    cfg = make(d, heads)
    return cfg.d == d and cfg.heads == heads


@pytest.mark.parametrize("patched", [False, True])
def test_a_sweep_that_patches_d_builds_another_model(patched):
    def make(d, heads):
        return GPTConfig(528, heads * (d // heads) if patched else d, heads, 2, 64)

    assert built_as_asked(make, 64, 2) and built_as_asked(make, 64, 4)
    if patched:
        assert not built_as_asked(make, 64, 3)


def test_the_grid_refuses_a_misspelt_hyperparameter():
    grid = module("grid15", HERE / "exercises" / "grid.py")
    assert grid.point(layers=4)["layers"] == 4
    with pytest.raises(TypeError, match="layer"):
        grid.point(layer=4)


@pytest.mark.reference
def test_the_cached_runs():
    import sys
    sys.path.insert(0, str(HERE / "exercises"))
    grid = module("grid15r", HERE / "exercises" / "grid.py")

    def mean(**changes):
        return statistics.mean(grid.run(seed, **changes)["val"] for seed in (1, 2, 3))

    shapes = [mean(d=d, layers=n) for d, n in ((96, 1), (64, 2), (48, 4), (32, 8))]
    assert shapes == sorted(shapes) and shapes[1] - shapes[0] > 0.1
    assert mean(heads=1) < mean(heads=8)
    assert mean(vocab=512) < mean(vocab=1024) < mean(vocab=2048)
    merges = grid.merges(2048)
    frozen = [tuple(p) for p in __import__("json").loads((DATA / "merges_512.json").read_text())]
    assert merges[:256] == frozen
