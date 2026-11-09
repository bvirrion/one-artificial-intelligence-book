import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from lab.run import RunConfig, killed_run, manifest, model_card, pretrain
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


KILLS = [700, 1300]  # the process is killed after these updates
run = straight()
with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
    killed = Path(tmp) / "killed"
    statuses = killed_run(RunConfig(), killed, KILLS)
    resumes = read(killed, "resumes.json")
    starts = [0] + [r["step"] for r in resumes]  # each process starts here and stops at its kill, or at 2,000
    done = sum(stop - start for start, stop in zip(starts, [*KILLS, 2000], strict=True))
    print(f"exit statuses {statuses}; resumed at {[r['step'] for r in resumes]}, the manifest unchanged: "
          f"{all(not r['differences'] for r in resumes)}; updates computed {done:,} for 2,000")
    verdict("manifest complete", manifest_complete, killed)
    verdict("log complete", log_complete, killed)
    verdict("card from the run", card_from_run, killed)
    verdict("resumed where predicted", resumed_where_predicted, killed, KILLS)
    verdict("same bits as straight", same_weights, killed, run)
    a, b = read_log(run / "log.jsonl"), read_log(killed / "log.jsonl")
    same = all(np.array_equal(a[k], b[k], equal_nan=True) for k in ("step", "loss", "lr", "norm", "val"))
    print(f"the two logs agree on every update's loss, rate, norm and held-out loss: {same}")
    print("updates      straight run: mean loss   killed run: mean loss")
    for i in range(0, 2000, 200):
        print(f"{i + 1:5d}-{i + 200:<5d}{a['loss'][i:i + 200].mean():25.4f}{b['loss'][i:i + 200].mean():24.4f}")
