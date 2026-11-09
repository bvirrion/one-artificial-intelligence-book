"""A small research platform (Book 8 ch. 26): one tool that launches a run from a config, queues runs under a limit
on processes, trains each on one or more ranks with lab.ddp, records it with lab.tracker, survives a kill through
Book 6's checkpoints, compares runs with their uncertainty, and reproduces a run or says what changed.

    root/index.jsonl, root/<id>/run.json, metrics.jsonl   lab.tracker's records; run.json also holds "schema",
                                                          "config_hash", "lock" (versions installed) and "result"
    root/<id>/attempts.jsonl  one line per attempt: start, end, the ranks it ran, and their exit codes
    root/<id>/ckpt.pt         the last checkpoint, written by rank 0 every `save_every` steps (lab.checkpoint)
    root/<id>/rank<r>.err     each rank's standard error

Real training of a small model on the sample corpus, on a laptop, with no claim about scale. Command line:
python -m lab.researchkit launch|compare|reproduce ..., run with no argument for the usage.
"""
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from lab import tracker
from lab.configs import as_dict, config_hash, load_config
from lab.runcache import PINNED, ROOT, atomic_save, cache_dir

SCHEMA = 2  # 1: before the lockfile was recorded
PORTS = range(29980, 29990)  # one per run that has more than one rank; Book 8 ch. 26's block


@dataclass(frozen=True)
class RunConfig:
    seed: int = 0
    lr: float = 3e-3
    steps: int = 60
    world: int = 1  # ranks
    d: int = 32
    batch: int = 8  # windows per rank and step
    block: int = 32
    data: str = "data/language-models/one_course_sample.txt"  # relative to the repository
    save_every: int = 10
    kill_at: int = 0  # 0: never; else rank 0 kills itself before this step, on the first attempt only


def tokens(path):
    """The token ids of a text file, cached under its content hash: tokenising takes seconds in every new process."""
    import torch

    from lab.data import DATA
    from lab.tokenizer import Tokenizer
    data = Path(path).read_bytes()
    cached = cache_dir() / f"rk-{hashlib.sha256(data).hexdigest()[:16]}.pt"
    if not cached.exists():
        tok = Tokenizer.load(DATA / "merges_512.json")
        atomic_save(torch.tensor(tok.encode(data.decode("utf8"))), cached)
    return torch.load(cached)


def code_files():
    """The files whose code decides a run's numbers."""
    from lab import checkpoint, data, ddp, model, tokenizer, trainer
    return [Path(m.__file__) for m in (sys.modules[__name__], checkpoint, data, ddp, model, tokenizer, trainer)]


def check_schema(record):
    if record.get("schema") != SCHEMA:
        raise ValueError(f"run {record.get('id')} was written by schema {record.get('schema')}; this platform reads"
                         f" schema {SCHEMA}: migrate the record, do not guess what it means")
    return record


def create(root, config_path=None, name="run", parent=None, **overrides):
    """Resolve a config (its file, then the overrides), and write a new run's record; nothing runs yet."""
    layers = ([config_path] if config_path else []) + ([[f"{k}={json.dumps(v)}" for k, v in overrides.items()]]
                                                      if overrides else [])
    config = load_config(RunConfig, *layers)
    run = tracker.start_run(root, name, as_dict(config), data=[ROOT / config.data], code=code_files(), parent=parent)
    run.record.update(schema=SCHEMA, config_hash=config_hash(config), status="queued",
                      lock={p: metadata.version(p) for p in ("torch", "numpy")})
    tracker._write_record(run.dir, run.record)
    return run.id


def train_rank(root, run_id, rank, port):
    """One rank of a run: build, resume from the checkpoint if there is one, train, record. Rank 0 saves and logs."""
    import torch
    import torch.nn.functional as F

    from lab import checkpoint, ddp
    from lab.model import TinyGPT
    from lab.trainer import evaluate, split
    record = check_schema(tracker.load_run(root, run_id))
    c = RunConfig(**record["config"])
    run, ckpt = tracker.attach(root, run_id), Path(root) / run_id / "ckpt.pt"
    train_data, val_data = split(tokens(ROOT / c.data))
    torch.manual_seed(c.seed)
    model = TinyGPT(512, d=c.d, block_size=c.block)
    state = checkpoint.TrainState(model, torch.optim.Adam(model.parameters(), lr=c.lr),
                                  torch.Generator().manual_seed(c.seed + 1), 0, record["config"])
    saved = checkpoint.load(ckpt, state).step if ckpt.exists() else None
    group = ddp.connect(rank, c.world, port, timeout=60) if c.world > 1 else None
    while state.step < c.steps:
        if rank == 0 and state.step % c.save_every == 0 and state.step not in (0, saved):
            checkpoint.save(ckpt, state)
        if rank == 0 and c.kill_at and state.step == c.kill_at and run.attempt == 1:
            os.kill(os.getpid(), signal.SIGKILL)  # fault injection, on purpose
        x, y = ddp.global_batch(train_data, state.data, c.world, c.batch, c.block, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        state.optimizer.zero_grad()
        loss.backward()
        if group:
            ddp.all_reduce_mean(group, model.parameters())
        state.optimizer.step()
        state.step += 1
        if rank == 0 and state.step % 10 == 0:
            run.log(state.step, loss=round(loss.item(), 6))
    final = {"digest": int(ddp.digest(model), 16)}
    if rank == 0:
        final["val"] = round(evaluate(model, val_data, c.block)[0], 6)
    run.log(c.steps, rank=rank, **final)


def supervise(root, run_id, port=None, attempts=3):
    """Start the ranks of a run as processes; if any fails, stop the others and start them again, up to `attempts`
    times, each resuming from the last checkpoint. Writes the result into the run's record."""
    root, record = Path(root), check_schema(tracker.load_run(root, run_id))
    world = record["config"]["world"]
    for attempt in range(1, attempts + 1):
        if attempt == 1:  # the record says attempt 1 since create()
            run = tracker.attach(root, run_id)
            run.record["status"] = "running"
            tracker._write_record(run.dir, run.record)
        else:
            run = tracker.start_run(root, record["name"], record["config"], run_id=run_id, resume=True)
        start, procs = time.time(), []
        for r in range(world):
            with open(root / run_id / f"rank{r}.err", "a") as err:
                procs.append(subprocess.Popen([sys.executable, "-m", "lab.researchkit", "rank", str(root), run_id,
                                               str(r), str(port or 0)], stderr=err, cwd=ROOT,
                                              env={**os.environ, **PINNED, "PYTHONPATH": str(ROOT / "code")}))
        while any(p.poll() is None for p in procs) and all(p.poll() in (None, 0) for p in procs):
            time.sleep(0.02)
        for p in procs:  # one rank failed: the others would wait for it until their timeout
            if p.poll() is None:
                p.kill()
            p.wait()
        codes = [p.returncode for p in procs]
        tracker._append(root / run_id / "attempts.jsonl", {"attempt": run.attempt, "start": start,
                                                          "end": time.time(), "world": world, "codes": codes})
        if all(code == 0 for code in codes):
            break
    rows, _ = tracker.read_lines(root / run_id / "metrics.jsonl")
    final = {row.get("rank", 0): row for row in rows if "digest" in row}
    digests = {f"{final[r]['digest']:012x}" for r in final}
    ok = all(code == 0 for code in codes) and len(final) == world
    run.record["result"] = {"val": final.get(0, {}).get("val"), "digest": min(digests) if digests else None,
                            "ranks_agree": len(digests) == 1, "attempts": run.attempt}
    run.finish("finished" if ok else "failed")
    return ok


class Queue:
    """Runs waiting under one root, started in the order submitted while their ranks fit under `max_procs`."""

    def __init__(self, root, max_procs=4):
        self.root, self.max_procs, self.waiting = Path(root), max_procs, []

    def submit(self, config_path=None, name="run", parent=None, **overrides):
        run_id = create(self.root, config_path, name, parent, **overrides)
        world = tracker.load_run(self.root, run_id)["config"]["world"]
        if world > self.max_procs:
            raise ValueError(f"run {run_id} needs {world} processes; the queue allows {self.max_procs}")
        self.waiting.append((run_id, world))
        return run_id

    def run(self, poll=0.02):
        """Start runs, first come first served, and wait for all; returns {run id: True if it finished}."""
        running, done, ports = {}, {}, list(PORTS)
        while self.waiting or running:
            while self.waiting and sum(w for _, w, _ in running.values()) + self.waiting[0][1] <= self.max_procs:
                run_id, world = self.waiting.pop(0)
                port = ports.pop(0) if world > 1 else 0
                running[run_id] = (subprocess.Popen([sys.executable, "-m", "lab.researchkit", "supervise",
                                                     str(self.root), run_id, str(port)], cwd=ROOT,
                                                    env={**os.environ, "PYTHONPATH": str(ROOT / "code")}), world, port)
            for run_id, (proc, _, port) in list(running.items()):
                if proc.poll() is not None:
                    done[run_id] = proc.returncode == 0
                    ports += [port] if port else []
                    del running[run_id]
            time.sleep(poll)
        return done


def launch(config_path, root, **overrides):
    """Create a run from a config, run it to the end, and return its identifier."""
    queue = Queue(root, max_procs=max(4, overrides.get("world", 1)))
    run_id = queue.submit(config_path, **overrides)
    queue.run()
    return run_id


def _settings(record):
    """The config without its seed, and the data actually read: runs of one setting differ only by seed."""
    return config_hash({k: v for k, v in record["config"].items() if k != "seed"}), record["data"]


def compare(root, ids):
    """One row per setting: its runs, mean validation loss and standard error over seeds, and what is suspect."""
    records = [check_schema(tracker.load_run(root, i)) for i in ids]
    data = [r["data"] for r in records]
    usual = max(set(data), key=data.count)
    rows = {}
    for r in records:
        rows.setdefault(_settings(r), []).append(r)
    out = []
    for runs in rows.values():
        vals = [r["result"]["val"] for r in runs]
        mean = sum(vals) / len(vals)
        se = (math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1) / len(vals)) if len(vals) > 1
              else math.nan)
        flags = [f for f, bad in (("other data", any(r["data"] != usual for r in runs)),
                                  ("one seed", len(runs) == 1),
                                  ("ranks disagree", not all(r["result"]["ranks_agree"] for r in runs)),
                                  ("versions differ", len({json.dumps(r["lock"]) for r in records}) > 1)) if bad]
        settings = {k: v for k, v in runs[0]["config"].items() if k != "seed"}
        out.append({"config": settings, "ids": [r["id"] for r in runs], "n": len(runs), "mean": mean, "se": se,
                    "data": runs[0]["data"][:12], "flags": flags})
    return sorted(out, key=lambda row: row["mean"])


@dataclass
class Report:
    run_id: str
    new_id: str
    same: bool  # the new run ends with the same weights, to the bit
    differences: dict  # field: (recorded, now), for what the record holds and this machine now has

    def __str__(self):
        lines = [f"reproduce {self.run_id} as {self.new_id}: " + ("same bytes" if self.same else "different bytes")]
        lines += [f"  {field}: recorded {old!r}, now {new!r}" for field, (old, new) in self.differences.items()]
        return "\n".join(lines)


def now_record(config):
    """What a run of `config` started now would record, for the fields that can change under it."""
    return {"data": tracker.file_hash([ROOT / config["data"]]), "code": tracker.file_hash(code_files()),
            "lock": {p: metadata.version(p) for p in ("torch", "numpy")},
            "environment": tracker.capture_environment()}


def reproduce(root, run_id, max_procs=4):
    """Run a recorded run again from its record, as a child of it, and say whether the bytes agree and what differs."""
    record = check_schema(tracker.load_run(root, run_id))
    now = now_record(record["config"])
    differences = tracker.diff_runs({k: record[k] for k in now}, now, sections=tuple(now))
    queue = Queue(root, max(max_procs, record["config"]["world"]))
    new_id = queue.submit(None, name=f"reproduce {run_id}", parent=run_id, **record["config"])
    queue.run()
    same = tracker.load_run(root, new_id)["result"]["digest"] == record["result"]["digest"]
    return Report(run_id, new_id, same, differences)


def paired(root, a_ids, b_ids):
    """The difference of validation loss, b minus a, over the seeds both have: its mean, standard error and count."""
    def by_seed(ids):
        return {r["config"]["seed"]: r["result"]["val"] for r in (tracker.load_run(root, i) for i in ids)}
    a, b = by_seed(a_ids), by_seed(b_ids)
    diffs = [b[s] - a[s] for s in sorted(set(a) & set(b))]
    mean = sum(diffs) / len(diffs)
    se = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs)) if len(diffs) > 1 else math.nan
    return mean, se, len(diffs)


def table(rows):
    """compare()'s rows as text."""
    out = []
    for row in rows:
        changed = ", ".join(f"{k}={v}" for k, v in row["config"].items()
                            if v != getattr(RunConfig, k) and k != "data")  # the data column says which data
        se = "      " if math.isnan(row["se"]) else f"{row['se']:.4f}"
        out.append(f"{changed or 'defaults':20s} n={row['n']}  val {row['mean']:.4f} +- {se}"
                   f"  data {row['data']}  {'; '.join(row['flags']) or 'ok'}")
    return "\n".join(out)


def _value(arg):
    key, text = arg.split("=", 1)
    try:
        return key, json.loads(text)
    except ValueError:
        return key, text  # a path or a word


USAGE = """usage: python -m lab.researchkit COMMAND [--root DIR] ...
  launch CONFIG.json [key=value ...]   create a run, run it, print its identifier
  compare ID ...                       one row per setting, with its standard error and flags
  reproduce ID                         run it again and report the bytes and what differs"""


def main(argv):
    root = Path("runs")
    if "--root" in argv:
        i = argv.index("--root")
        root, argv = Path(argv[i + 1]), argv[:i] + argv[i + 2:]
    if not argv:
        print(USAGE)
        return 2
    command, args = argv[0], argv[1:]
    if command == "launch":
        print(launch(args[0], root, **dict(_value(a) for a in args[1:])))
    elif command == "compare":
        print(table(compare(root, args)))
    elif command == "reproduce":
        report = reproduce(root, args[0])
        print(report)
        return 0 if report.same else 1
    elif command == "supervise":
        return 0 if supervise(Path(args[0]), args[1], int(args[2]) or None) else 1
    elif command == "rank":
        train_rank(Path(args[0]), args[1], int(args[2]), int(args[3]))
    else:
        print(USAGE)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
