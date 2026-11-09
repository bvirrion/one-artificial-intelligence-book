"""lab.runplan: a sheet adds up its lines, the failure line has the closed form, the drawn finish times agree with
it, and the gate refuses a rehearsal that skipped a check."""
import json
import math
import shutil
from dataclasses import replace

import numpy as np
import pytest
from lab.run import RunConfig, killed_run
from lab.runplan import finish_time, go_no_go, plan, save_plan


def test_a_sheet_counts_the_run_and_its_lines_add_up():
    cfg = RunConfig(steps=6000)
    p = plan(cfg, 6000 * 16 * 64, 40_000.0, ckpt_seconds=0.5, eval_fraction=0.1, fixed={"launch": 3.0})
    assert p.parameters == 171_264 and p.updates == 6000
    assert p.checkpoint_bytes == 3 * 4 * 171_264
    assert p.lines["updates"] == pytest.approx(6000 * 1024 / 40_000)
    assert p.lines["evaluation"] == pytest.approx(0.1 * p.lines["updates"])
    assert p.lines["checkpoints"] == pytest.approx(12 * 0.5)
    assert p.seconds == pytest.approx(sum(p.lines.values()))
    lean = plan(cfg, 6000 * 16 * 64, 40_000.0, optimiser=None)
    assert p.memory["total"] - lean.memory["total"] == 2 * 4 * 171_264


def test_the_failure_line_solves_the_wall_time_and_the_draws_agree_with_it():
    cfg = RunConfig(steps=6000)
    p = plan(cfg, 6000 * 1024, 1000.0, machines=8, mtbf_hours=40.0, ckpt_seconds=10.0, restart_seconds=60.0,
             interval=600.0)
    work = p.lines["updates"] + p.lines["checkpoints"]
    rate, lost = 8 / (40 * 3600), (p.interval + 10) / 2 + 60
    assert p.interval == pytest.approx(6144 / 10)  # whole saves: ten of 614.4 s
    assert p.lines["failures"] == pytest.approx(work * rate * lost / (1 - rate * lost))
    drawn = finish_time(p, n=4000, seed=1)
    assert drawn.min() >= work - 1e-6
    assert drawn.mean() == pytest.approx(p.seconds, rel=0.01)
    assert np.array_equal(drawn, finish_time(p, n=4000, seed=1))
    calm = replace(p, mtbf_hours=None)
    assert np.allclose(finish_time(calm, n=10), work)


def test_the_gate_passes_a_scaled_rehearsal_and_names_what_a_bad_one_skipped(tmp_path):
    rate = 40_000.0
    for name, cfg, kills in (("good", replace(RunConfig(), steps=40, warmup=1, eval_every=10, checkpoint_every=10),
                              [15]),
                             ("bad", replace(RunConfig(), steps=40), [15])):
        run = tmp_path / name
        run.mkdir()
        save_plan(plan(cfg, cfg.steps * 1024, rate), run / "plan.json")
        (run / "kills.json").write_text(json.dumps(kills))
        killed_run(cfg, run, kills)
    good = [p for p in go_no_go(tmp_path / "good") if not p.startswith("rate")]  # this machine's rate is not 40,000
    assert good == []
    bad = go_no_go(tmp_path / "bad")  # no checkpoint before its kill, no evaluation, and so no card: run.py's card
    assert any(p.startswith("restart") for p in bad) and "card: no card.md" in bad  # needs one evaluation
    shutil.copytree(tmp_path / "good", tmp_path / "late")
    m = json.loads((tmp_path / "late" / "manifest.json").read_text())
    m["code"] = "0" * 12
    (tmp_path / "late" / "manifest.json").write_text(json.dumps(m))
    assert any("the code changed" in p for p in go_no_go(tmp_path / "late"))
    (tmp_path / "late" / "plan.json").unlink()
    assert "plan: no plan.json" in go_no_go(tmp_path / "late")
    assert math.isfinite(json.loads((tmp_path / "good" / "result.json").read_text())["held_out"])
