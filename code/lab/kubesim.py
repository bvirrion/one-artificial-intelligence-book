"""A teaching simulator of what a training job meets in Kubernetes: not Kubernetes, and no cluster behind it.

API objects are dictionaries, read from YAML and checked against FIELDS, a small table written by hand from the
Kubernetes API reference (v1.37). Controllers are reconcile functions called once per tick. The scheduler places
pods one at a time, or a job's pods all together (a gang). A pod is either simulated, a run of TICKS ticks that
advances only while every pod of its job is running, or a real process started by the Cluster's runner.
"""
import copy
import itertools
import os
import random
import signal
import string
import subprocess
import time

import yaml

BANNER = "kubesim: a teaching simulator, not Kubernetes"
POLL = 0.05  # seconds a tick lasts when pods are real processes

META = {"apiVersion": str, "kind": str, "metadata": dict, "metadata.name": str, "metadata.labels": dict,
        "metadata.annotations": dict}
POD_SPEC = {"containers": list, "containers[].name": str, "containers[].image": str, "containers[].command": list,
            "containers[].args": list, "containers[].env": list, "containers[].env[].name": str,
            "containers[].env[].value": str, "containers[].resources": dict, "containers[].resources.requests": dict,
            "containers[].resources.limits": dict, "restartPolicy": str, "priorityClassName": str, "hostname": str,
            "subdomain": str, "terminationGracePeriodSeconds": int}
FIELDS = {
    "Pod": {**META, "spec": dict, **{"spec." + k: v for k, v in POD_SPEC.items()}},
    "Job": {**META, "spec": dict, "spec.completions": int, "spec.parallelism": int, "spec.completionMode": str,
            "spec.backoffLimit": int, "spec.template": dict, "spec.template.metadata": dict,
            "spec.template.metadata.labels": dict, "spec.template.spec": dict,
            **{"spec.template.spec." + k: v for k, v in POD_SPEC.items()}},
    "Service": {**META, "spec": dict, "spec.clusterIP": str, "spec.selector": dict},
    "PriorityClass": {**META, "value": int, "description": str, "preemptionPolicy": str},
}


def check(obj):
    """The fields of an object that the table does not know, or whose type is wrong: an empty list if none."""
    table, errors = FIELDS.get(obj.get("kind")), []
    if table is None:
        return [f"unknown kind {obj.get('kind')!r}"]

    def walk(value, path, shown):
        want = table.get(path)
        if want is None:
            errors.append(f'unknown field "{shown}"')
        elif not isinstance(value, want) or (want is int and isinstance(value, bool)):
            errors.append(f'field "{shown}": want {want.__name__}, got {type(value).__name__}')
        elif want is dict and any(k.startswith(path + ".") for k in table):
            for key, item in value.items():
                walk(item, f"{path}.{key}", f"{shown}.{key}")
        elif want is list and any(k.startswith(path + "[].") for k in table):
            for i, item in enumerate(value):
                for key, x in (item.items() if isinstance(item, dict) else []):
                    walk(x, f"{path}[].{key}", f"{shown}[{i}].{key}")

    for key, value in obj.items():
        walk(value, key, key)
    return errors


def load(text):
    """Every object of a YAML text, checked; a ValueError names the bad fields."""
    objs = [o for o in yaml.safe_load_all(text) if o]
    for obj in objs:
        if errors := check(obj):
            raise ValueError(f"{obj.get('kind')}/{obj.get('metadata', {}).get('name')}: " + "; ".join(errors))
    return objs


def quantity(text):
    """'2', '500m', '3Gi', '512Mi' -> a number (cores, or GiB)."""
    text = str(text)
    for suffix, scale in (("m", 1e-3), ("Gi", 1.0), ("Mi", 1 / 1024)):
        if text.endswith(suffix):
            return float(text[: -len(suffix)]) * scale
    return float(text)


def env_of(pod):
    return {e["name"]: e.get("value", "") for c in pod["spec"]["containers"] for e in c.get("env", [])}


def resources(pod, which):
    out = {}
    for c in pod["spec"]["containers"]:
        for key, value in c.get("resources", {}).get(which, {}).items():
            out[key] = out.get(key, 0.0) + quantity(value)
    return out


class Cluster:
    """Nodes with cpu (and optionally memory), the objects applied, a clock, and an event log."""

    def __init__(self, nodes, scheduler="pod_at_a_time", runner=None, seed=0, memory=None, shuffle=False,
                 min_count=None):
        self.nodes, self.memory, self.shuffle, self.min_count = dict(nodes), dict(memory or {}), shuffle, min_count
        self.scheduler, self.runner, self.rng = scheduler, runner, random.Random(seed)
        self.objects, self.log, self.t, self.lost = {}, [], 0, set()
        self.controllers = [job_controller]
        self.procs, self.serial = {}, itertools.count()

    # -- the API server
    def apply(self, obj):
        objs = load(obj) if isinstance(obj, str) else [obj]
        for o in objs:
            if errors := check(o):
                raise ValueError("; ".join(errors))
            o = copy.deepcopy(o)
            o["status"] = {"phase": "Pending"} if o["kind"] == "Pod" else {"failed": 0, "succeeded": 0}
            o["status"]["created"] = next(self.serial)
            self.objects[(o["kind"], o["metadata"]["name"])] = o
            self.event(o, "created")
        return objs

    def get(self, kind, name):
        return self.objects.get((kind, name))

    def list(self, kind, **labels):
        return [o for (k, _), o in self.objects.items() if k == kind
                and all(o["metadata"].get("labels", {}).get(a) == b for a, b in labels.items())]

    def delete(self, kind, name, reason="deleted"):
        obj = self.objects.pop((kind, name), None)
        if obj is not None and kind == "Pod" and obj["status"]["phase"] in ("Pending", "Running"):
            self.stop(obj, reason)
        return obj

    def event(self, obj, message):
        self.log.append((self.t, f"{obj['kind'].lower()}/{obj['metadata']['name']}", message))

    def events(self, since=0, match=""):
        return [f"{t:>4}  {who:<22} {msg}" for t, who, msg in self.log if t >= since and match in f"{who} {msg}"]

    # -- the clock
    def tick(self, controllers=()):
        """One round: every controller reconciles, the scheduler places, the nodes run their pods."""
        self.t += 1
        for reconcile in [*self.controllers, *controllers]:
            reconcile(self)
        self.schedule()
        self.run_pods()
        if self.runner:
            time.sleep(POLL)

    def run(self, until, controllers=(), limit=10_000):
        """Tick until until(cluster) is true, or `limit` ticks; the number of ticks."""
        start = self.t
        while not until(self) and self.t - start < limit:
            self.tick(controllers)
        return self.t - start

    # -- the scheduler
    def free(self):
        cpu = {n: c for n, c in self.nodes.items() if n not in self.lost}
        mem = dict(self.memory)
        for pod in self.list("Pod"):
            node = pod["status"].get("node")
            if node in cpu and pod["status"]["phase"] in ("Pending", "Running"):
                cpu[node] -= resources(pod, "requests").get("cpu", 1.0)
                if node in mem:
                    mem[node] -= resources(pod, "requests").get("memory", 0.0)
        return cpu, mem

    def fits(self, pod, cpu, mem):
        need = resources(pod, "requests")
        for node in sorted(cpu):
            if cpu[node] >= need.get("cpu", 1.0) and mem.get(node, 1e18) >= need.get("memory", 0.0):
                return node
        return None

    def priority(self, pod):
        pc = self.get("PriorityClass", pod["spec"].get("priorityClassName", ""))
        return pc["value"] if pc else 0

    def schedule(self):
        pending = [p for p in self.list("Pod") if p["status"]["phase"] == "Pending" and not p["status"].get("node")]
        pending.sort(key=lambda p: (-self.priority(p), p["status"]["created"]))
        if self.shuffle:  # pods of jobs made at the same time reach the scheduler in an order nobody controls
            self.rng.shuffle(pending)
        groups = [[p] for p in pending]
        waiting = self.__dict__.setdefault("waiting", set())
        if self.scheduler == "gang":
            by_job = {}
            for p in pending:
                by_job.setdefault(p["metadata"].get("labels", {}).get("job-name", p["metadata"]["name"]), []).append(p)
            groups = list(by_job.values())
        for group in groups:
            cpu, mem = self.free()
            job = self.get("Job", group[0]["metadata"].get("labels", {}).get("job-name", ""))
            want = len(group)
            if job and self.scheduler == "gang":  # a gang: its minimum count of pods, or none of them
                want = self.min_count or job["spec"].get("parallelism", 1)
            placed = []
            for pod in group:
                node = self.fits(pod, cpu, mem)
                if node is None:
                    break
                placed.append((pod, node))
                cpu[node] -= resources(pod, "requests").get("cpu", 1.0)
                mem[node] = mem.get(node, 1e18) - resources(pod, "requests").get("memory", 0.0)
            if len(placed) < min(want, len(group)) or not placed:
                key = job["metadata"]["name"] if job and self.scheduler == "gang" else group[0]["metadata"]["name"]
                if not self.preempt(group[0]) and key not in waiting:
                    waiting.add(key)  # said once, as the scheduler's event is
                    self.event(job if key != group[0]["metadata"]["name"] else group[0],
                               f"Unschedulable: {len(placed)} of {min(want, len(group))} pods fit")
                continue
            waiting.discard(job["metadata"]["name"] if job and self.scheduler == "gang" else "")
            for pod, node in placed:
                waiting.discard(pod["metadata"]["name"])
                pod["status"].update(node=node, phase="Running", started=self.t, progress=0)
                self.event(pod, f"Scheduled on {node}")
                self.start(pod)

    def preempt(self, pod):
        """Evict lower-priority pods from one node so that `pod` fits; True if it did."""
        mine, need = self.priority(pod), resources(pod, "requests").get("cpu", 1.0)
        cpu, _ = self.free()
        for node in sorted(cpu):
            victims = sorted((p for p in self.list("Pod") if p["status"].get("node") == node
                              and p["status"]["phase"] == "Running" and self.priority(p) < mine), key=self.priority)
            room, chosen = cpu[node], []
            for v in victims:
                if room >= need:
                    break
                chosen.append(v)
                room += resources(v, "requests").get("cpu", 1.0)
            if room >= need and chosen:
                for v in chosen:
                    self.event(v, f"Preempted by pod/{pod['metadata']['name']}")
                    self.stop(v, "Preempted")
                return True
        return False

    # -- the nodes
    def start(self, pod):
        if self.runner is None:
            return
        env = {**os.environ, **env_of(pod), "HOSTNAME": pod["spec"].get("hostname", pod["metadata"]["name"])}
        index = pod["metadata"].get("annotations", {}).get("batch.kubernetes.io/job-completion-index")
        if index is not None:
            env["JOB_COMPLETION_INDEX"] = index
        self.procs[pod["metadata"]["name"]] = self.runner(pod["spec"]["containers"][0]["command"], env)

    def stop(self, pod, reason, code=143):
        """End a pod: SIGTERM, and SIGKILL after its grace period; simulated pods may save within the grace."""
        proc = self.procs.pop(pod["metadata"]["name"], None)
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                code = proc.wait(timeout=pod["spec"].get("terminationGracePeriodSeconds", 30))
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
        job = self.get("Job", pod["metadata"].get("labels", {}).get("job-name", ""))
        env = env_of(pod)
        grace = pod["spec"].get("terminationGracePeriodSeconds", 30)
        if job and self.runner is None and int(env.get("SAVE", 10**9)) <= grace:
            job["status"]["saved"] = job["status"].get("progress", 0)  # the save fits in the grace period
        pod["status"].update(phase="Failed", reason=reason, exitCode=code)
        self.event(pod, f"Failed: {reason}")
        self.broke(pod)

    def broke(self, pod):
        """A pod of a job has ended badly: its group is gone, and only pods started after now can make a new one."""
        job = self.get("Job", pod["metadata"].get("labels", {}).get("job-name", ""))
        if job is not None:
            job["status"]["broken"] = self.t

    def lose_node(self, node):
        """A machine stops answering: its processes freeze with their sockets open, and its pods are marked failed."""
        self.lost.add(node)
        for pod in self.list("Pod"):
            if pod["status"].get("node") == node and pod["status"]["phase"] == "Running":
                proc = self.procs.pop(pod["metadata"]["name"], None)
                if proc is not None:
                    proc.send_signal(signal.SIGSTOP)
                    self.frozen = [*getattr(self, "frozen", []), proc]
                pod["status"].update(phase="Failed", reason="NodeLost", exitCode=None)
                self.event(pod, f"Failed: NodeLost ({node} stopped answering)")
                self.broke(pod)

    def run_pods(self):
        for pod in self.list("Pod"):
            if pod["status"]["phase"] != "Running":
                continue
            name = pod["metadata"]["name"]
            if name in self.procs:
                code = self.procs[name].poll()
                if code is not None:
                    del self.procs[name]
                    phase = "Succeeded" if code == 0 else "Failed"
                    pod["status"].update(phase=phase, exitCode=code, reason="Completed" if code == 0 else "Error")
                    self.event(pod, f"{phase}: exit code {code}")
                    if code != 0:
                        self.broke(pod)
                continue
            self.simulate(pod)

    def simulate(self, pod):
        env, job = env_of(pod), self.get("Job", pod["metadata"].get("labels", {}).get("job-name", ""))
        limit = resources(pod, "limits").get("memory")
        peaked = self.t - pod["status"]["started"] >= int(env.get("PEAK_AT", 1))
        if limit is not None and "MEMORY_PEAK" in env and peaked:
            if quantity(env["MEMORY_PEAK"]) > limit:
                pod["status"].update(phase="Failed", reason="OOMKilled", exitCode=137)
                self.event(pod, "Failed: OOMKilled, exit code 137")
                self.broke(pod)
                return
        if "TICKS" not in env:
            return  # a pod with no work to do runs until it is deleted
        if job is not None:
            peers = [p for p in self.list("Pod", **{"job-name": job["metadata"]["name"]})
                     if p["status"]["phase"] == "Running"]
            if len(peers) < job["spec"].get("parallelism", 1):
                return  # a training process waits for its peers, holding its slot
            if pod is not peers[0]:
                return  # the job's progress advances once a tick, counted on its first pod
            s = job["status"]
            if "broken" in s:  # a peer was lost: the survivors wait on a group that no longer exists
                if any(p["status"]["started"] <= s["broken"] for p in peers):
                    return
                del s["broken"]
                s["progress"] = s.get("saved", 0)  # all new: they meet again and resume from the last save
                self.event(job, f"resumed from step {s['progress']}")
            s["progress"] = s.get("progress", s.get("saved", 0)) + 1
            if "EVERY" in env and s["progress"] % int(env["EVERY"]) == 0:
                s["saved"] = s["progress"]
            if s["progress"] >= int(env["TICKS"]):
                for p in peers:
                    p["status"].update(phase="Succeeded", exitCode=0)
                    self.event(p, "Succeeded")
            return
        pod["status"]["progress"] += 1
        if pod["status"]["progress"] >= int(env["TICKS"]):
            pod["status"].update(phase="Succeeded", exitCode=0)
            self.event(pod, "Succeeded")

    def close(self):
        """Kill every process the cluster started, frozen or not."""
        for proc in [*self.procs.values(), *getattr(self, "frozen", [])]:
            proc.kill()
            proc.wait()
        self.procs, self.frozen = {}, []


def suffix(rng):
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(5))


def job_controller(cluster):
    """The Job controller's reconcile: one pod per index still to do, replacements for failed pods, and the end."""
    for job in cluster.list("Job"):
        s, spec, name = job["status"], job["spec"], job["metadata"]["name"]
        if s.get("condition"):
            continue
        pods = cluster.list("Pod", **{"job-name": name})
        s["failed"] = sum(p["status"]["phase"] == "Failed" for p in pods)
        done = {p["metadata"]["annotations"]["batch.kubernetes.io/job-completion-index"]
                for p in pods if p["status"]["phase"] == "Succeeded"}
        if len(done) >= spec.get("completions", 1):
            s["condition"] = "Complete"
            cluster.event(job, "Complete")
            continue
        if s["failed"] > spec.get("backoffLimit", 6):
            s["condition"] = "Failed"
            cluster.event(job, f"Failed: BackoffLimitExceeded ({s['failed']} pods failed)")
            for p in pods:
                if p["status"]["phase"] in ("Pending", "Running"):
                    cluster.stop(p, "DeadlineExceeded")
            continue
        active = {p["metadata"]["annotations"]["batch.kubernetes.io/job-completion-index"]
                  for p in pods if p["status"]["phase"] in ("Pending", "Running")}
        for index in map(str, range(spec.get("completions", 1))):
            if index in done or index in active or len(active) >= spec.get("parallelism", 1):
                continue
            pod = {"apiVersion": "v1", "kind": "Pod",
                   "metadata": {"name": f"{name}-{index}-{suffix(cluster.rng)}",
                                "labels": {**spec["template"].get("metadata", {}).get("labels", {}), "job-name": name},
                                "annotations": {"batch.kubernetes.io/job-completion-index": index}},
                   "spec": copy.deepcopy(spec["template"]["spec"])}
            if spec.get("completionMode") == "Indexed":
                pod["spec"]["hostname"] = f"{name}-{index}"
            cluster.apply(pod)
            active.add(index)
