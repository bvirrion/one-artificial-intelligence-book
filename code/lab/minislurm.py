"""minislurm: a teaching stand-in for a few Slurm commands, built in Book 8 ch. 15. It is not Slurm.

Real: bash runs each job script, srun starts real processes, and the signals and exit codes are the system's.
Modelled: NODES virtual nodes of one task each, all on this machine; a first-come queue (lab.schedsim.fifo, no
backfill); time limits in seconds, written in --time's formats; KillWait of 2 s (Slurm's default is 30); a --signal
sent exactly at its lead (Slurm may send it up to 60 s early); accounting. Option forms, variable names, state names
and the exit-code format follow the Slurm 26.05 documentation, for the subset below; anything else is refused.

    python -m lab.minislurm sbatch [--wait] [options] script [args]   submit; with --wait, run the queue and report
    python -m lab.minislurm srun [-n N] command ...                    inside a job: start the tasks of a job step
    python -m lab.minislurm requeue JOBID                              inside a job: run it again once it ends
    python -m lab.minislurm hostnames NODELIST                         node[1-3] -> node1 node2 node3
"""
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from lab.schedsim import Job, fifo

BANNER = "minislurm: a teaching stand-in, not Slurm"
NODES, KILLWAIT, POLL = 4, 2.0, 0.02
OPTIONS = {"--job-name": "name", "-J": "name", "--ntasks": "ntasks", "-n": "ntasks", "--time": "time", "-t": "time",
           "--signal": "signal", "--array": "array", "-a": "array", "--dependency": "dependency", "-d": "dependency",
           "--output": "output", "-o": "output"}
FLAGS = {"--requeue": "requeue", "--wait": "wait", "-W": "wait"}


def parse_options(words):
    """sbatch's options, in the forms --opt=v, --opt v, -o v and -ov; the first word that is not one ends them."""
    opts, i = {}, 0
    while i < len(words) and words[i].startswith("-"):
        word = words[i]
        name, eq, value = word.partition("=")
        if name in FLAGS:
            opts[FLAGS[name]] = True
        elif name in OPTIONS and eq:
            opts[OPTIONS[name]] = value
        elif name in OPTIONS:
            i += 1
            opts[OPTIONS[name]] = words[i]
        elif word[:2] in OPTIONS and not word.startswith("--"):
            opts[OPTIONS[word[:2]]] = word[2:]
        else:
            raise SystemExit(f"sbatch: unrecognized option '{word}'")
        i += 1
    return opts, words[i:]


def script_options(path):
    """The #SBATCH lines at the top of a script; the first command line ends them, as in sbatch."""
    words = []
    for line in Path(path).read_text().splitlines()[1:]:
        if line.startswith("#SBATCH"):
            words += shlex.split(line[len("#SBATCH"):], comments=True)
        elif line.strip() and not line.startswith("#"):
            break
    return parse_options(words)[0]


def seconds(text):
    """--time: minutes, minutes:seconds, hours:minutes:seconds, days-hours, days-hours:minutes[:seconds]."""
    days, _, rest = text.rpartition("-")
    parts = [int(p) for p in rest.split(":")]
    if days:
        parts += [0] * (3 - len(parts))
        return int(days) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]
    parts = [0] * (3 - len(parts)) + parts if len(parts) > 1 else [0, parts[0], 0]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def parse_signal(text):
    """--signal=[B:]SIG[@TIME]: (signal number, seconds before the limit, batch shell only)."""
    batch, _, rest = text.rpartition(":") if text.startswith("B:") else ("", "", text)
    name, _, lead = rest.partition("@")
    num = int(name) if name.isdigit() else signal.Signals["SIG" + name.removeprefix("SIG")].value
    return num, int(lead or 60), batch == "B"


def nodelist(nodes):
    """node1 node2 node4 -> node[1-2,4]"""
    nums, out = sorted(int(n.removeprefix("node")) for n in nodes), []
    for n in nums:
        if out and out[-1][1] == n - 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    ranges = ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)
    return f"node{nums[0]}" if len(nums) == 1 else f"node[{ranges}]"


def hostnames(text):
    m = re.fullmatch(r"node\[(.*)\]", text)
    if not m:
        return [text]
    out = []
    for part in m[1].split(","):
        a, _, b = part.partition("-")
        out += [f"node{i}" for i in range(int(a), int(b or a) + 1)]
    return out


class Cluster:
    """A queue over virtual nodes; run() starts jobs as nodes free up and returns when nothing more can run."""

    def __init__(self, root, nodes=NODES, killwait=KILLWAIT):
        self.root, self.killwait = Path(root), killwait
        self.free, self.jobs, self.next_id, self.t0 = [f"node{i}" for i in range(1, nodes + 1)], {}, 1, time.monotonic()

    def sbatch(self, script, *args, **cli):
        opts = {**script_options(script), **cli}
        first = self.next_id
        tasks = [None]
        if "array" in opts:
            spec, _, limit = opts["array"].partition("%")
            tasks = [i for p in spec.split(",") for i in (range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1))]
        for task in tasks:
            jid = str(self.next_id) if task is None else f"{first}_{task}"
            self.jobs[jid] = {"id": jid, "num": self.next_id, "script": str(script), "args": args, "opts": opts,
                              "array": (first, task, int(limit) if task is not None and limit else None),
                              "name": opts.get("name", Path(script).name), "ntasks": int(opts.get("ntasks", 1)),
                              "limit": seconds(opts["time"]) if "time" in opts else None, "state": "PENDING",
                              "exit": "0:0", "submit": self.now(), "restarts": 0, "start": None, "end": None,
                              "used": 0.0, "reason": ""}
            self.next_id += 1
        print(f"Submitted batch job {first}")
        return str(first)

    def now(self):
        return time.monotonic() - self.t0

    def _eligible(self, job):
        if "dependency" not in job["opts"]:
            return True
        kind, *ids = job["opts"]["dependency"].split(":")
        done = [self.jobs[i] for i in ids]
        want = {"afterok": {"COMPLETED"}, "afternotok": {"FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL"},
                "afterany": {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL"}}[kind]
        never = any(d["state"] not in ("PENDING", "RUNNING") and d["state"] not in want for d in done)
        job["reason"] = "DependencyNeverSatisfied" if never else "Dependency"
        return all(d["state"] in want for d in done)

    def _start(self, job):
        nodes, self.free = self.free[: job["ntasks"]], self.free[job["ntasks"]:]
        first, task, _ = job["array"]
        env = {**os.environ, "SLURM_JOB_ID": str(job["num"]), "SLURM_JOB_NAME": job["name"],
               "SLURM_NTASKS": str(job["ntasks"]), "SLURM_NNODES": str(len(nodes)),
               "SLURM_JOB_NODELIST": nodelist(nodes), "SLURM_SUBMIT_DIR": os.getcwd(), "MINISLURM_ROOT": str(self.root)}
        if task is not None:
            env.update(SLURM_ARRAY_JOB_ID=str(first), SLURM_ARRAY_TASK_ID=str(task))
        if job["restarts"]:
            env["SLURM_RESTART_COUNT"] = str(job["restarts"])
        out = open(self.root / f"slurm-{job['id']}.out", "a")
        job.update(nodes=nodes, state="RUNNING", started=self.now(), signalled=False, term=None, reason="",
                   proc=subprocess.Popen(["bash", job["script"], *job["args"]], stdout=out, stderr=subprocess.STDOUT,
                                         env=env, start_new_session=True))
        job["start"] = job["start"] if job["start"] is not None else job["started"]

    def _steps(self, job):
        """The process ids of the job's srun tasks that are still registered."""
        pids = []
        for f in self.root.glob(f"tasks-{job['num']}.*"):
            pids += [int(p) for p in f.read_text().split()]
        return pids

    def _tick(self, job):
        """Signals and limits for one running job; True once it has ended."""
        proc, ran = job["proc"], self.now() - job["started"]
        if job["limit"] is not None and "signal" in job["opts"] and not job["signalled"]:
            num, lead, batch = parse_signal(job["opts"]["signal"])
            if ran >= job["limit"] - lead:
                job["signalled"] = True
                for pid in [proc.pid] if batch else self._steps(job):
                    try:
                        os.kill(pid, num)
                    except ProcessLookupError:
                        pass
        if job["limit"] is not None and job["term"] is None and ran >= job["limit"]:
            job["term"] = self.now()  # every process of the job: SIGTERM, then SIGKILL after KillWait
            os.killpg(proc.pid, signal.SIGTERM)
        if job["term"] is not None and self.now() - job["term"] >= self.killwait and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        if proc.poll() is None:
            return False
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # tasks the script left behind end with it
        except ProcessLookupError:
            pass
        rc = proc.returncode
        job["exit"] = f"{rc}:0" if rc >= 0 else f"0:{-rc}"
        job["state"] = "TIMEOUT" if job["term"] is not None else "COMPLETED" if rc == 0 else "FAILED"
        job["end"], job["used"] = self.now(), job["used"] + (self.now() - job["started"]) * job["ntasks"]
        self.free = sorted(self.free + job["nodes"], key=lambda n: int(n[4:]))
        flag = self.root / f"requeue-{job['num']}"
        if flag.exists():
            flag.unlink()
            job.update(state="PENDING", restarts=job["restarts"] + 1, reason="BeginTime")
        return True

    def report(self):
        """Every job's output file, in the order of submission."""
        for job in self.jobs.values():
            path = self.root / f"slurm-{job['id']}.out"
            if path.exists():
                print(f"--- slurm-{job['id']}.out ({job['state']}, exit code {job['exit']})")
                for line in path.read_text().splitlines():
                    print(f"  | {line}")

    def run(self, until=None):
        """Start what can start, in submission order; return when no job is running and none can start, or at
        `until` seconds after the cluster was made, leaving running jobs running."""
        running = self.__dict__.setdefault("running", [])
        while until is None or self.now() < until:
            queue = [j for j in self.jobs.values() if j["state"] == "PENDING" and self._eligible(j)]
            busy = {}
            for j in running:
                busy[j["array"][0]] = busy.get(j["array"][0], 0) + 1
            queue = [j for j in queue if j["array"][2] is None or busy.get(j["array"][0], 0) < j["array"][2]]
            by_id = {j["id"]: j for j in queue}
            for picked in fifo([Job(j["id"], j["ntasks"], 0.0) for j in queue], len(self.free)):
                self._start(by_id[picked.id])
                running.append(by_id[picked.id])
                first = by_id[picked.id]["array"]
                if first[2] is not None and sum(r["array"][0] == first[0] for r in running) >= first[2]:
                    break  # the array's limit is reached: look again at the next tick
            if not running:
                return
            time.sleep(POLL)
            running[:] = [j for j in running if not self._tick(j)]

    def squeue(self):
        lines = [f"{'JOBID':>8} {'NAME':<14} {'ST':<3} {'TASKS':>5}  NODELIST(REASON)"]
        short = {"PENDING": "PD", "RUNNING": "R"}
        for j in self.jobs.values():
            if j["state"] in short:
                where = nodelist(j["nodes"]) if j["state"] == "RUNNING" else f"({j['reason'] or 'Priority'})"
                lines.append(f"{j['id']:>8} {j['name']:<14} {short[j['state']]:<3} {j['ntasks']:>5}  {where}")
        return "\n".join(lines)

    def sacct(self):
        lines = [f"{'JobID':<8} {'JobName':<14} {'State':<10} {'ExitCode':>8} {'Restarts':>8} {'Wait':>6}"
                 f" {'Elapsed':>8} {'CPU-s':>7}"]
        for j in self.jobs.values():
            wait = f"{j['start'] - j['submit']:.0f}s" if j["start"] is not None else "-"
            ran = f"{j['end'] - j['start']:.0f}s" if j["end"] is not None and j["state"] != "PENDING" else "-"
            lines.append(f"{j['id']:<8} {j['name']:<14} {j['state']:<10} {j['exit']:>8} {j['restarts']:>8} {wait:>6}"
                         f" {ran:>8} {j['used']:>7.0f}")
        return "\n".join(lines)


def srun(words):
    """A job step: start the job's tasks (or -n of them), each with its rank in SLURM_PROCID; wait for all."""
    n = int(os.environ["SLURM_NTASKS"])
    if words[:1] == ["-n"]:
        n, words = int(words[1]), words[2:]
    root, job = Path(os.environ["MINISLURM_ROOT"]), os.environ["SLURM_JOB_ID"]
    step = len(list(root.glob(f"tasks-{job}.*")))
    nodes = hostnames(os.environ["SLURM_JOB_NODELIST"])
    procs = [subprocess.Popen(words, env={**os.environ, "SLURM_PROCID": str(i), "SLURM_LOCALID": "0",
                                          "SLURM_NODEID": str(i), "SLURMD_NODENAME": nodes[i], "SLURM_NTASKS": str(n),
                                          "SLURM_STEP_ID": str(step)}) for i in range(n)]
    (root / f"tasks-{job}.{step}").write_text(" ".join(str(p.pid) for p in procs))
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2, signal.SIGINT):  # srun passes signals to its tasks
        signal.signal(sig, lambda num, _frame: [p.send_signal(num) for p in procs if p.poll() is None])
    codes = [p.wait() for p in procs]
    return max(c if c >= 0 else 128 - c for c in codes)


def main(argv):
    command, words = argv[0], argv[1:]
    if command == "srun":
        return srun(words)
    if command == "requeue":
        (Path(os.environ["MINISLURM_ROOT"]) / f"requeue-{words[0]}").touch()
        return 0
    if command == "hostnames":
        print("\n".join(hostnames(words[0])))
        return 0
    if command != "sbatch":
        raise SystemExit(f"minislurm: {command} is not part of the stand-in")
    print(BANNER, flush=True)
    opts, rest = parse_options(words)
    wait = opts.pop("wait", False)
    with tempfile.TemporaryDirectory(prefix="minislurm-") as root:
        cluster = Cluster(root)
        jid = cluster.sbatch(rest[0], *rest[1:], **opts)
        if not wait:
            print("(without --wait the stand-in has no daemon to run it: nothing ran)")
            return 0
        cluster.run()
        cluster.report()
        jobs = [j for j in cluster.jobs.values() if j["id"].split("_")[0] == jid]
        for j in jobs:
            print(f"job {j['id']}: {j['state']}, exit code {j['exit']}, restarts {j['restarts']}"
                  + (f", reason {j['reason']}" if j["state"] == "PENDING" else ""))
        return max(int(j["exit"].split(":")[0]) if j["exit"].endswith(":0") else 1 for j in jobs)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
