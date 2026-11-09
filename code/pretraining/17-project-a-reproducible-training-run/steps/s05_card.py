import json
import shutil
import sys
import tempfile
from pathlib import Path

from lab.run import RunConfig, manifest, model_card, pretrain
from lab.runcache import cache_dir
from lab.runlog import read_log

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
print((run / "card.md").read_text(encoding="utf8"), end="")
held_out, at_1500 = read(run, "result.json")["held_out"], read_log(run / "log.jsonl")["val"][1499]
with tempfile.TemporaryDirectory(dir=RUNS) as tmp:  # a card typed from the dashboard at update 1,500
    for name in ("manifest.json", "result.json", "log.jsonl"):
        shutil.copy(run / name, tmp)
    typed = model_card(tmp).replace(f"held-out loss {held_out:.3f}", f"held-out loss {at_1500:.3f}")
    (Path(tmp) / "card.md").write_text(typed, encoding="utf8")
    verdict("typed card from the run", card_from_run, tmp)
    made, kept = model_card(tmp).split(), typed.split()
    for i in (i for i, (x, y) in enumerate(zip(made, kept, strict=True)) if x != y):
        print(f"  typed: {' '.join(kept[i - 2:i + 1])}   the run's files: {' '.join(made[i - 2:i + 1])}")
