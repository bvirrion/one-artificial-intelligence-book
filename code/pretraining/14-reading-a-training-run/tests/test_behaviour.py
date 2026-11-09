"""What the chapter claims about its log, its smoothing, its hooks and its band, on small cases: CI checks this."""
import ast
from pathlib import Path

import numpy as np
import torch
from lab.gpt import GPT, GPTConfig

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))

    def named(target):
        return getattr(target, "id", "") in names or any(getattr(e, "id", "") in names for e in getattr(target, "elts", []))

    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(named(t) for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def test_the_log_reads_back_with_nan_where_a_metric_is_missing(tmp_path):
    ns = defs("s01_jsonl.py", "RunLog", "read_log")
    log = ns["RunLog"](tmp_path / "run.jsonl")
    for step in range(5):
        log.log(step, loss=float(step), **({"val": 9.0} if step == 4 else {}))
    log.close()
    back = ns["read_log"](tmp_path / "run.jsonl")
    assert back["loss"].tolist() == [0, 1, 2, 3, 4] and np.isnan(back["val"][:4]).all() and back["val"][4] == 9


def test_the_moving_average_starts_unbiased_and_lags_a_trend_by_beta_over_one_minus_beta():
    ns = defs("s04_smooth.py", "ema", "window_mean")
    assert np.allclose(ns["ema"](np.full(30, 4.0), 0.999), 4.0)
    ramp = np.arange(3000.0)
    for beta in (0.9, 0.99):
        assert abs(ramp[-1] - ns["ema"](ramp, beta)[-1] - beta / (1 - beta)) < 1e-6
    assert ns["window_mean"](np.arange(4.0), 2).tolist() == [0, 0.5, 1.5, 2.5]


def test_hooks_record_only_while_on():
    ns = defs("s06_activations.py", "HookStats")
    model = GPT(GPTConfig(16, d=8, heads=2, layers=1, block_size=4))
    hooks = ns["HookStats"]({"block0": model.blocks[0]})
    x = torch.zeros(1, 4, dtype=torch.long)
    model(x)
    assert hooks.pop() == {}
    hooks.on = True
    model(x)
    assert sorted(hooks.pop()) == ["block0_max", "block0_mean", "block0_std"] and hooks.pop() == {}


def test_band_and_spike():
    ns = defs("s11_seeds.py", "band", "spike")
    low, mid, high = ns["band"]([{"m": np.array([1.0, 5.0])}, {"m": np.array([3.0, 4.0])}, {"m": np.array([2.0, 6.0])}], "m")
    assert low.tolist() == [1, 4] and mid.tolist() == [2, 5] and high.tolist() == [3, 6]
    norm = np.ones(400)
    norm[300] = 2.5
    assert ns["spike"](np.ones(400)) == 1.0 and ns["spike"](norm) == 2.5
