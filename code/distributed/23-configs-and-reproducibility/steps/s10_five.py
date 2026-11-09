"""A new file: the run of three weeks ago, and today's. Five things changed in between: a typo in the experiment's
file, the team's default learning rate, one word of the data, the thread count and the kernels. Each alone, then all."""
import json
import tempfile
from pathlib import Path

from lab.configs import load_config
from lab.runcache import ROOT
from tiny import SAMPLE, TrainConfig, one_word, run_child

CHANGES = ("typo", "team", "data", "threads", "kernels")


def setup(root, changes):
    """The config and the environment variables of a run with `changes` applied, loaded the tolerant way."""
    root = Path(root)
    (root / "team.json").write_text(json.dumps({"lr": 0.003 if "team" in changes else 0.01}))
    (root / "experiment.json").write_text(json.dumps({("lr_rate" if "typo" in changes else "lr"): 0.01, "seed": 1}))
    text = (ROOT / SAMPLE).read_text(encoding="utf8")
    (root / "corpus.txt").write_text(one_word(text)[0] if "data" in changes else text, encoding="utf8")
    config = load_config(TrainConfig, root / "team.json", root / "experiment.json", {"data": str(root / "corpus.txt")},
                         strict=False)
    env = {"OMP_NUM_THREADS": "2" if "threads" in changes else "1"}
    if "kernels" in changes:
        env["ATEN_CPU_CAPABILITY"] = "default"
    return config, env


def run(changes):
    with tempfile.TemporaryDirectory() as root:
        config, env = setup(root, changes)
        return run_child(config, **env)


if __name__ == "__main__":
    then = run(())
    print(f"three weeks ago:                val {then.val:.6f}             weights {then.weights}")
    for changes in [(c,) for c in CHANGES] + [("typo", "team"), CHANGES]:
        now = run(changes)
        print(f"{'+'.join(changes):31s} val {now.val:.6f} ({now.val - then.val:+.6f})  "
              f"weights {'same' if now.weights == then.weights else 'different'}")
