"""An experiment tracker (Book 8 ch. 22): many run directories under one root, an index of them, and the queries that
make "which run was that, and why does it differ from this one?" a lookup.

    root/index.jsonl          one line per event of any run: {"run", "name", "event", "time"}
    root/<id>/run.json        the run's record: name, config, code and data hashes, environment, command, parent, status
    root/<id>/metrics.jsonl   one line per call to Run.log: {"step", "attempt", **metrics}
    root/<id>/artifacts.jsonl one line per file the run produced: {"path", "sha256", "bytes", "step"}

Every line is appended with one write to a file opened with O_APPEND, so lines from several processes never
interleave; a process killed during a write can leave a last line that is not whole, and the readers skip it.
start_run(..., resume=True) with the identifier of an existing run resumes it: the attempt counter grows, and
read_metrics keeps, for each step, the line of the newest attempt. Without resume=True an identifier that exists is an
error, so that two runs that drew the same identifier cannot merge. Nothing here asks who the user is or what the
machine is called.
"""
import hashlib
import json
import os
import platform
import secrets
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository: code under it counts as the run's code


def _append(path, record):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, (json.dumps(record, sort_keys=True) + "\n").encode())
    finally:
        os.close(fd)


def _append_bytes(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_APPEND)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def read_lines(path):
    """The whole JSON lines of a file, and how many lines were skipped because they did not parse."""
    try:
        text = Path(path).read_bytes().decode("utf8", errors="replace")
    except FileNotFoundError:
        return [], 0
    rows, torn = [], 0
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            torn += 1
    return rows, torn


def file_hash(paths):
    """sha256 over the contents of the files, in sorted order of their paths, each preceded by its path."""
    h = hashlib.sha256()
    for p in sorted(Path(p).resolve() for p in paths):
        name = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name
        h.update(name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def code_files():
    """Every source file under the repository that this process has imported, and the script it runs."""
    files = {Path(sys.argv[0]).resolve()} if sys.argv and sys.argv[0].endswith(".py") else set()
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and os.path.isabs(path) and path.endswith(".py") and Path(path).resolve().is_relative_to(ROOT / "code"):
            files.add(Path(path).resolve())  # the repository's code, not the libraries of .venv
    return sorted(files)


def capture_environment():
    """Facts about the software and the machine that can change a result; none that names a person or a host."""
    import numpy
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
            "machine": platform.machine(), "system": platform.system(), "cpus": os.cpu_count(),
            "threads": torch.get_num_threads(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}


class Run:
    def __init__(self, root, run_id, record, attempt):
        self.root, self.id, self.record, self.attempt = Path(root), run_id, record, attempt
        self.dir = self.root / run_id

    def log(self, step, rank=None, **metrics):
        """One line of metrics for `step`; plain numbers only. `rank` is kept when given."""
        for name, value in metrics.items():
            if not isinstance(value, int | float):
                raise TypeError(f"metric {name} is a {type(value).__name__}, not a number")
        row = {"step": step, "attempt": self.attempt, **metrics}
        if rank is not None:
            row["rank"] = rank
        _append(self.dir / "metrics.jsonl", row)

    def artifact(self, path, step=None):
        """Record a file the run produced, by path and content hash."""
        data = Path(path).read_bytes()
        _append(self.dir / "artifacts.jsonl", {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                                               "bytes": len(data), "step": step})

    def finish(self, status="finished"):
        self.record["status"] = status
        _write_record(self.dir, self.record)
        _append(self.root / "index.jsonl", {"run": self.id, "name": self.record["name"], "event": status,
                                            "time": time.time()})


def _write_record(directory, record):
    tmp = directory / "run.json.tmp"
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True))
    os.replace(tmp, directory / "run.json")  # chapter 14's atomic replacement: a reader sees the old or the new


def start_run(root, name, config, run_id=None, data=(), parent=None, code=None, resume=False):
    """Start a run, or resume the run `run_id` if it exists and `resume` is true. `data` are the files it reads;
    `code` the files of its code (default: every repository file imported so far); `parent` the identifier of a run
    it starts from."""
    root = Path(root)
    run_id = run_id or secrets.token_hex(6)
    directory = root / run_id
    if (directory / "run.json").exists():
        if not resume:
            raise FileExistsError(f"run {run_id} exists: pass resume=True to resume it")
        record = json.loads((directory / "run.json").read_text())
        record["attempts"] += 1
        record["status"] = "running"
        event = "resumed"
        metrics = directory / "metrics.jsonl"
        if metrics.exists() and metrics.stat().st_size and metrics.read_bytes()[-1:] != b"\n":
            _append_bytes(metrics, b"\n")  # end a line torn by the kill, or the next line would join it
    else:
        directory.mkdir(parents=True, exist_ok=False)
        files = code if code is not None else code_files()
        record = {"id": run_id, "name": name, "config": config, "code": file_hash(files),
                  "code_files": [str(Path(f).resolve().relative_to(ROOT)) if Path(f).resolve().is_relative_to(ROOT)
                                 else Path(f).name for f in files],
                  "data": file_hash(data), "environment": capture_environment(),
                  "command": [Path(sys.argv[0]).name, *sys.argv[1:]] if sys.argv else [], "parent": parent,
                  "attempts": 1, "status": "running"}
        event = "started"
    _write_record(directory, record)
    _append(root / "index.jsonl", {"run": run_id, "name": name, "event": event, "time": time.time()})
    return Run(root, run_id, record, record["attempts"])


def attach(root, run_id):
    """The run `run_id` as seen by another process of it, such as another rank: same attempt, nothing recorded."""
    record = load_run(root, run_id)
    return Run(root, run_id, record, record["attempts"])


def load_run(root, run_id):
    return json.loads((Path(root) / run_id / "run.json").read_text())


def read_metrics(root, run_id, rank=0):
    """The metrics of a run by step: for each step, the line of the newest attempt; lines of other ranks are left
    out. Returns ({step: row}, number of torn lines skipped)."""
    rows, torn = read_lines(Path(root) / run_id / "metrics.jsonl")
    by_step = {}
    for row in rows:
        if row.get("rank", rank) != rank:
            continue
        if row["step"] not in by_step or row["attempt"] >= by_step[row["step"]]["attempt"]:
            by_step[row["step"]] = row
    return dict(sorted(by_step.items())), torn


def _field(record, dotted):
    value = record
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def find_runs(root, **where):
    """The records of the runs whose fields equal the values given: a field of the record, such as `status`, or else
    of its config, such as `lr`; a double underscore reaches inside, `environment__torch` or `opt__beta`.
    The runs come in the order they were started."""
    events, _ = read_lines(Path(root) / "index.jsonl")
    order = {}
    for i, event in enumerate(events):
        order.setdefault(event["run"], i)
    found = []
    for path in sorted(Path(root).glob("*/run.json"), key=lambda p: (order.get(p.parent.name, len(order)), p)):
        record = json.loads(path.read_text())
        ok = True
        for key, want in where.items():
            dotted = key.replace("__", ".")
            have = _field(record if dotted.split(".")[0] in record else record["config"], dotted)
            ok = ok and have == want
        if ok:
            found.append(record)
    return found


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        out = {}
        for key, inner in value.items():
            out.update(_flatten(inner, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: value}


def diff_runs(a, b, sections=("config", "code", "data", "environment", "command", "parent")):
    """What differs between two run records, field by field: {field: (a's value, b's value)}."""
    fa, fb = _flatten({s: a.get(s) for s in sections}), _flatten({s: b.get(s) for s in sections})
    return {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}


def lineage(root, run_id):
    """The run, its parent, its parent's parent, and so on: [(id, name, data hash)]."""
    chain = []
    while run_id:
        if run_id in [c[0] for c in chain]:
            raise ValueError(f"the parents of {chain[0][0]} form a cycle at {run_id}")
        record = load_run(root, run_id)
        chain.append((run_id, record["name"], record["data"][:12]))
        run_id = record.get("parent")
    return chain
