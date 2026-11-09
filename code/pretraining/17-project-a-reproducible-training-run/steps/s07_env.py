import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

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


def rerun(manifest_path, out, **env):
    """A colleague's rerun: a new process, given only the manifest, with env changed in its environment. Returns
    what it prints."""
    out.mkdir()
    shutil.copy(manifest_path, out.parent / "given.json")
    command = [sys.executable, "-m", "lab.run", str(out), "--manifest", str(out.parent / "given.json")]
    done = subprocess.run(command, env={**os.environ, **env}, capture_output=True, text=True, check=True)
    return done.stdout


run = straight()
with tempfile.TemporaryDirectory(dir=RUNS) as tmp:  # the same machine, told to use its plainest kernels
    print(rerun(run / "manifest.json", Path(tmp) / "rerun", ATEN_CPU_CAPABILITY="default"), end="")
    verdict("rerun has the same bits", same_weights, run, Path(tmp) / "rerun")
    a, b = read(run, "result.json"), read(Path(tmp) / "rerun", "result.json")
    print(f"held-out loss {a['held_out']:.6f} and {b['held_out']:.6f}; by subject, largest gap "
          f"{max(abs(a['by_domain'][k] - b['by_domain'][k]) for k in a['by_domain']):.6f}")
