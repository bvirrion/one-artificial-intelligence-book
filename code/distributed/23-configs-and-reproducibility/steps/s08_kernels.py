"""A new file: the kernels PyTorch picks for the processor. Two variables that choose them, the same lockfile, and
what lab.configs.capture records inside each run."""
from lab.configs import check_lock
from lab.runcache import ROOT
from tiny import TrainConfig, run_child

config = TrainConfig()
base = run_child(config)
print("pinned run captured:", base.captured["cpu_capability"], base.captured["vars"]["ATEN_CPU_CAPABILITY"])
for name, value in [("ATEN_CPU_CAPABILITY", "default"), ("OPENBLAS_CORETYPE", "Prescott")]:
    run = run_child(config, **{name: value})
    print(f"{name}={value}: weights {'same' if run.weights == base.weights else 'different'}, "
          f"val {'same' if run.val == base.val else 'different'}")
    before, after = base.captured["vars"], run.captured["vars"]
    changed = {k: (before[k], after[k]) for k in before if after[k] != before[k]}
    print(f"  capture: cpu_capability {run.captured['cpu_capability']}, variables changed {changed}")
print("lockfile differences:", check_lock(ROOT / "requirements.txt"))
