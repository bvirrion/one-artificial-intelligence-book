import json
import sys
import tempfile
from pathlib import Path

import lab.run
import torch
from lab.run import RunConfig, killed_run, manifest, model_card, pretrain
from lab.runcache import cache_dir
from lab.trainer import windows

sys.stdout.reconfigure(line_buffering=True)
RUNS = cache_dir() / "pretraining-17"
NEEDED = ("config", "config_hash", "code", "data", "tokenizer", "python", "torch", "numpy", "threads", "kernels", "env")


def read(run, name):
    return json.loads((Path(run) / name).read_text(encoding="utf8"))


def manifest_complete(run):
    """The manifest names all that a rerun needs, and its hashes are those of the code and data here, now."""
    saved = read(run, "manifest.json")
    missing = [k for k in NEEDED if k not in saved]
    if missing:
        return f"no {', '.join(missing)}"
    now = manifest(RunConfig(**saved["config"]))
    stale = [k for k in ("code", "data", "tokenizer") if saved[k] != now[k]]
    return f"the {', '.join(stale)} here differ from the run's" if stale else ""


def log_complete(run):
    """One line per update, in order, none twice."""
    lines = (Path(run) / "log.jsonl").read_text(encoding="utf8").splitlines()
    steps, n = [json.loads(line)["step"] for line in lines], read(run, "manifest.json")["config"]["steps"]
    return "" if steps == list(range(n)) else f"{len(steps)} lines for {n} updates, {n - len(set(steps))} missing"


def card_from_run(run):
    """The card on disk is the card that the run's own files give."""
    same = (Path(run) / "card.md").read_text(encoding="utf8") == model_card(run)
    return "" if same else "card.md is not the card of this run"


def resumed_where_predicted(run, kills):
    """Each resume began at the last checkpoint before its kill."""
    every = read(run, "manifest.json")["config"]["checkpoint_every"]
    predicted, found = [k // every * every for k in kills], read(run, "result.json")["resumed_at"]
    return "" if found == predicted else f"resumed at {found}, predicted {predicted}"


def same_weights(run, other):
    """Two runs of one manifest end with the same fingerprint."""
    a, b = read(run, "result.json")["digest"], read(other, "result.json")["digest"]
    return "" if a == b else f"fingerprints {a} and {b}"


def verdict(name, check, *args):
    try:
        problem = check(*args)
    except FileNotFoundError as error:
        problem = f"no {Path(error.filename).name}"
    print(f"{name:25s} {'FAIL: ' + problem if problem else 'pass'}")


def straight():
    """The book's run, straight through, in its run directory; not run again when its result is there."""
    run = RUNS / "straight"
    if not (run / "result.json").exists():
        pretrain(RunConfig(), run)
    return run


ORIGINAL = {name: getattr(lab.run, name) for name in ("_resume", "_flush", "manifest", "model_card", "EvalHook",
                                                       "_data_generator")}
generators = []


def resume_at_zero(state, path):
    return 0


def cursor_lost(state, path):
    step = ORIGINAL["_resume"](state, path)
    state.data.manual_seed(state.config["seed"])  # the generator starts again instead of going on
    return step


def not_flushed(log):
    pass


def typed_card(run):  # the held-out loss typed from the last 64-window number on the dashboard
    card, r = ORIGINAL["model_card"](run), read(run, "result.json")
    last = [json.loads(line) for line in (Path(run) / "log.jsonl").read_text(encoding="utf8").splitlines()][-1]
    return card.replace(f"held-out loss {r['held_out']:.3f}", f"held-out loss {last['val']:.3f}")


def without_environment(cfg):
    return {k: v for k, v in ORIGINAL["manifest"](cfg).items() if k not in ("env", "kernels")}


def remembered_generator(cfg):
    generators.append(ORIGINAL["_data_generator"](cfg))
    return generators[-1]


class LeakyEval(ORIGINAL["EvalHook"]):
    """Fresh windows at each evaluation, drawn with the training run's generator."""

    def __init__(self, data, n_windows, every, seed=0, block_size=64):
        super().__init__(data, n_windows, every, seed, block_size)
        self.data, self.n, self.T = data, n_windows, block_size

    def __call__(self, step, model):
        if (step + 1) % self.every == 0:
            starts = torch.randint(len(self.data) - self.T - 1, (self.n,), generator=generators[-1])
            self.x, self.y = windows(self.data, starts, self.T)
        return super().__call__(step, model)


MUTANTS = {"none": {}, "resume at zero": {"_resume": resume_at_zero}, "cursor lost": {"_resume": cursor_lost},
           "log not flushed": {"_flush": not_flushed}, "card typed by hand": {"model_card": typed_card},
           "manifest without env": {"manifest": without_environment},
           "eval on training generator": {"_data_generator": remembered_generator, "EvalHook": LeakyEval}}
SHORT, KILLS = RunConfig(steps=200, eval_every=50, checkpoint_every=50), [110, 160]


def checks(tmp):
    """Every acceptance check, on the short run: straight, killed twice, and straight evaluating twice as often."""
    straight, killed, often = (Path(tmp) / name for name in ("straight", "killed", "often"))
    pretrain(SHORT, straight)
    killed_run(SHORT, killed, KILLS)
    pretrain(RunConfig(steps=200, eval_every=25, checkpoint_every=50), often)
    return [manifest_complete(killed), log_complete(killed), card_from_run(killed),
            resumed_where_predicted(killed, KILLS), same_weights(killed, straight), same_weights(straight, often)]


print(f"{'mutant':27s}manifest  log    card   resumed  killed=straight  cadence")
for name, patch in MUTANTS.items():
    for attribute, value in {**ORIGINAL, **patch}.items():
        setattr(lab.run, attribute, value)
    with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
        found = checks(tmp)
    print(f"{name:27s}" + "".join(f"{'FAIL' if f else 'pass':{w}s}" for f, w in zip(found, (10, 7, 7, 9, 17, 7),
                                                                                       strict=True)).rstrip())
    for problem in filter(None, found):
        print(f"    {problem}")
