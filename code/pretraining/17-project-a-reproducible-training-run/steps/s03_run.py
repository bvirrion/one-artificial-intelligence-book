import json
import sys
from pathlib import Path

import torch
from lab.ddp import digest
from lab.gpt import GPT, GPTConfig
from lab.run import RunConfig, manifest, model_card, pretrain
from lab.runcache import cache_dir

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


run = straight()
for path in sorted(run.iterdir()):  # text files hold the run's time, so their length in bytes varies: count lines
    text = path.suffix != ".pt"
    size = path.read_text(encoding="utf8").count("\n") if text else path.stat().st_size
    print(f"{path.name:15s}{size:>10,} {'lines' if text else 'bytes'}")
ch16 = GPT(GPTConfig(528, 64, 4, 2, 64))  # G3, as ch. 16 kept it after its run's 2,000th update
ch16.load_state_dict(torch.load(cache_dir() / "pretraining-16" / "base" / "2000.pt"))
result = read(run, "result.json")
print(f"fingerprint {result['digest']}; ch. 16's loop, the same recipe: {digest(ch16)}; "
      f"held-out loss {result['held_out']:.4f}")
verdict("manifest complete", manifest_complete, run)
verdict("log complete", log_complete, run)
verdict("card from the run", card_from_run, run)
verdict("resumed where predicted", resumed_where_predicted, run, [])
