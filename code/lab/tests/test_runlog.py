"""lab.runlog: the log's round trip, the smoothing, the hooks, the band and the chart helper."""
import numpy as np
import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.runlog import EvalHook, HookStats, RunLog, band, ema, excursion, read_log, write_csv


def test_log_round_trip_with_metrics_at_two_rates(tmp_path):
    with RunLog(tmp_path / "run.jsonl") as log:
        for step in range(4):
            log.log(step, loss=1.0 / (step + 1), **({"val": 2.0} if step % 2 else {}))
    back = read_log(tmp_path / "run.jsonl")
    assert list(back) == ["step", "loss", "val"] and back["loss"][3] == 0.25
    assert np.isnan(back["val"][0]) and back["val"][1] == 2.0


def test_log_refuses_a_tensor(tmp_path):
    with RunLog(tmp_path / "run.jsonl") as log, pytest.raises(TypeError, match="item"):
        log.log(0, loss=torch.tensor(1.0))


def test_ema_is_unbiased_at_the_start_and_lags_a_ramp():
    assert np.allclose(ema(np.full(50, 3.0), 0.99), 3.0)
    ramp = np.arange(5000.0)
    assert abs((ramp - ema(ramp, 0.99))[-1] - 99) < 1e-6  # beta / (1 - beta) steps behind


def test_hooks_record_only_when_on_and_go_away():
    model = GPT(GPTConfig(16, d=8, heads=2, layers=2, block_size=4))
    hooks = HookStats(model)
    x = torch.zeros(1, 4, dtype=torch.long)
    model(x)
    assert hooks.pop() == {}
    hooks.on = True
    model(x)
    assert sorted(hooks.pop()) == sorted(f"block{i}_{s}" for i in (0, 1) for s in ("mean", "std", "max"))
    hooks.remove()
    model(x)
    assert hooks.pop() == {}


def test_band_and_excursion():
    logs = [{"m": np.array([1.0, 2.0])}, {"m": np.array([3.0, 2.0])}, {"m": np.array([2.0, 5.0])}]
    low, mid, high = band(logs, "m")
    assert list(low) == [1, 2] and list(mid) == [2, 2] and list(high) == [3, 5]
    assert list(excursion([2.0, 8.0], low, high)) == [0.0, 1.0]


def test_write_csv(tmp_path):
    write_csv(tmp_path / "a.csv", step=[1, 2], loss=[3.25, 3.0])
    assert (tmp_path / "a.csv").read_text() == "step,loss\n1,3.25\n2,3\n"
    with pytest.raises(ValueError):
        write_csv(tmp_path / "b.csv", step=[1], loss=[1, 2])


def test_watch_is_quiet_on_noise_and_names_each_fault():
    from lab.runlog import Watch
    rng = np.random.default_rng(0)
    watch = Watch()
    quiet = [watch.check(t, loss=3.5 + 0.1 * rng.standard_normal(), norm=0.5 + 0.05 * rng.random(), lr=1e-3,
                         ratio=2e-3 * (1 + 0.1 * rng.random()), skipped=0) for t in range(300)]
    assert not any(quiet)
    assert watch.check(300, loss=6.0, norm=0.5, lr=1e-3, ratio=2e-3) == ["loss spike"]
    assert watch.check(301, loss=3.5, norm=5.0, lr=1e-3, ratio=2e-3) == ["norm spike"]
    assert watch.check(302, loss=3.5, norm=0.5, lr=1e-3, ratio=0.0) == ["update stalled"]
    assert watch.check(303, loss=float("nan"), skipped=1) == ["loss not finite", "update skipped"]
    assert watch.check(304, val=3.0) == [] and watch.check(305, val=3.2) == ["held-out rising"]


def test_the_eval_hook_scores_on_its_cadence_and_draws_nothing_from_the_run():
    torch.manual_seed(0)
    model = GPT(GPTConfig(16, d=8, heads=2, layers=1, block_size=4)).train()
    data = torch.randint(16, (200,))
    hook = EvalHook(data, n_windows=5, every=3, block_size=4)
    state = torch.random.get_rng_state()
    assert hook(0, model) == {} and hook(1, model) == {}
    first = hook(2, model)
    assert set(first) == {"val"} and hook(5, model) == first  # the same windows each time
    assert torch.equal(torch.random.get_rng_state(), state) and model.training


def test_a_resumed_log_keeps_the_lines_before_the_resume_and_drops_a_cut_line(tmp_path):
    path = tmp_path / "log.jsonl"
    with RunLog(path) as log:
        for step in range(5):
            log.log(step, loss=float(step))
    with path.open("a", encoding="utf8") as f:
        f.write('{"step": 5, "lo')  # a line cut by a kill
    with RunLog(path, keep_below=3) as log:
        log.log(3, loss=30.0)
    assert list(read_log(path)["loss"]) == [0.0, 1.0, 2.0, 30.0]
