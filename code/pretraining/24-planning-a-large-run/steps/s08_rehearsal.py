import json
import math
from contextlib import redirect_stderr
from dataclasses import replace

import numpy as np
from lab.run import RunConfig, killed_run
from lab.runcache import cache_dir
from lab.runlog import read_log
from lab.runplan import plan, save_plan

OUT = cache_dir() / "pretraining-24"
rate = json.loads((OUT / "plan.json").read_text(encoding="utf8"))
rate = rate["tokens"] / rate["lines"]["updates"]  # the laptop's measured rate, from the run's plan
full = RunConfig(steps=6000)
rehearsals = {"steps only": (replace(full, steps=60), [30]),  # 1 % of the updates, every cadence as it was
              "scaled": (replace(full, steps=60, warmup=1, eval_every=10, checkpoint_every=20), [30, 50])}
for name, (cfg, kills) in rehearsals.items():
    run = OUT / f"rehearsal-{name.replace(' ', '-')}"
    if not (run / "exits.json").exists():
        run.mkdir(parents=True, exist_ok=True)
        save_plan(plan(cfg, cfg.steps * cfg.batch * cfg.block_size, rate), run / "plan.json")
        (run / "kills.json").write_text(json.dumps(kills))
        with open(run / "stderr.txt", "w", buffering=1) as err, redirect_stderr(err):  # the children's errors
            (run / "exits.json").write_text(json.dumps(killed_run(cfg, run, kills)))
    log, result = read_log(run / "log.jsonl"), json.loads((run / "result.json").read_text(encoding="utf8"))
    errors = (run / "stderr.txt").read_text(encoding="utf8").splitlines()
    print(f"{name}: {cfg.steps} updates, killed after {kills}; exits {json.loads((run / 'exits.json').read_text())}, "
          f"resumed at {result['resumed_at']}, {'last error ' + errors[-1] if errors else 'no error'}")
    print(f"  evaluations logged {np.isfinite(log.get('val', [])).sum()}, checkpoints "
          f"{cfg.steps // cfg.checkpoint_every}, peak rate reached {max(log['lr']) / cfg.peak:.0%}, "
          f"held-out loss {result['held_out']:.3f} (untrained {math.log(528):.3f})")
