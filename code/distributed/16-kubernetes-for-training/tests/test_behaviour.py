"""What the chapter claims about Kubernetes' objects and controllers, on the simulator: this is what CI checks. No
sockets and no real training; the runner test starts `true`."""
import copy
import random
import subprocess
from pathlib import Path

import pytest
from lab import kubesim
from lab.kubesim import Cluster, load, quantity

HERE = Path(__file__).resolve().parents[1]
MANIFESTS = (HERE / "steps" / "train.yaml").read_text()


def job(name, pods, ticks, **extra):
    env = [{"name": "TICKS", "value": str(ticks)}] + [{"name": k, "value": str(v)} for k, v in extra.items()]
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name},
            "spec": {"completions": pods, "parallelism": pods, "completionMode": "Indexed",
                     "template": {"spec": {"restartPolicy": "Never", "containers": [{
                         "name": "t", "image": "python:3.12", "command": ["python", "t.py"], "env": env,
                         "resources": {"requests": {"cpu": "1"}}}]}}}}


# The field table.

def test_the_printed_manifests_pass():
    service, train = load(MANIFESTS)
    assert service["spec"]["clusterIP"] == "None" and train["spec"]["completionMode"] == "Indexed"


@pytest.mark.parametrize("change,problem", [
    (("resources:", "resource:"), 'unknown field "spec.template.spec.containers[0].resource"'),
    (("parallelism: 4 ", 'parallelism: "4" '), 'field "spec.parallelism": want int, got str'),
    (("subdomain: train", "subDomain: train"), 'unknown field "spec.template.spec.subDomain"'),
    (("kind: Job", "kind: Jobs"), "unknown kind 'Jobs'"),
])
def test_planted_mistakes_are_refused(change, problem):
    with pytest.raises(ValueError, match=problem.replace("[", r"\[").replace("]", r"\]")):
        load(MANIFESTS.replace(*change))


def test_quantities():
    assert [quantity(q) for q in ("2", "500m", "3Gi", "512Mi")] == [2.0, 0.5, 3.0, 0.5]


# The reconcile loop.

def keeper(want):
    def reconcile(cluster):
        have = [p for p in cluster.list("Pod", app="w") if p["status"]["phase"] in ("Pending", "Running")]
        for i in range(want - len(have)):
            cluster.apply({"apiVersion": "v1", "kind": "Pod", "metadata": {"name": f"w-{cluster.t}-{i}",
                           "labels": {"app": "w"}}, "spec": {"containers": [{"name": "w", "image": "x"}]}})
        for pod in have[want:]:
            cluster.delete("Pod", pod["metadata"]["name"])
    return reconcile


@pytest.mark.parametrize("start,want", [(0, 3), (5, 3), (3, 3), (2, 0), (7, 4)])
def test_reconcile_converges_from_any_start(start, want):
    cluster = Cluster({"n1": 8})
    keeper(start)(cluster)
    cluster.tick([keeper(want)])
    live = [p for p in cluster.list("Pod", app="w") if p["status"]["phase"] in ("Pending", "Running")]
    assert len(live) == want
    cluster.tick([keeper(want)])
    assert len(cluster.list("Pod", app="w")) == want  # and then nothing changes


# The Job controller.

def test_indexed_pods_carry_their_index():
    cluster = Cluster({"n1": 4})
    cluster.apply(job("j", 3, 2))
    cluster.tick()
    pods = cluster.list("Pod", **{"job-name": "j"})
    assert sorted(p["metadata"]["annotations"]["batch.kubernetes.io/job-completion-index"] for p in pods) == ["0", "1", "2"]
    assert sorted(p["spec"]["hostname"] for p in pods) == ["j-0", "j-1", "j-2"]


def test_a_failed_pod_is_replaced_with_its_index_and_counted():
    cluster = Cluster({"n1": 4})
    spec = job("j", 1, 10, MEMORY_PEAK="3Gi", PEAK_AT=2)
    spec["spec"]["backoffLimit"] = 1
    spec["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"] = {"memory": "2Gi"}
    cluster.apply(spec)
    cluster.run(lambda c: c.get("Job", "j")["status"].get("condition"))
    pods = cluster.list("Pod", **{"job-name": "j"})
    assert [p["status"]["reason"] for p in pods] == ["OOMKilled", "OOMKilled"]
    assert {p["status"]["exitCode"] for p in pods} == {137}
    assert {p["metadata"]["annotations"]["batch.kubernetes.io/job-completion-index"] for p in pods} == {"0"}
    assert cluster.get("Job", "j")["status"]["condition"] == "Failed"  # 2 failures > backoffLimit 1


def test_a_limit_above_the_peak_completes():
    cluster = Cluster({"n1": 4})
    spec = job("j", 1, 10, MEMORY_PEAK="3Gi", PEAK_AT=2)
    spec["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"] = {"memory": "4Gi"}
    cluster.apply(spec)
    cluster.run(lambda c: c.get("Job", "j")["status"].get("condition"))
    assert cluster.get("Job", "j")["status"]["condition"] == "Complete"


# Scheduling: pod at a time deadlocks on the planted input; a gang never places part of a job.

def test_pod_at_a_time_deadlocks_on_the_planted_input():
    cluster = Cluster({"node1": 3, "node2": 3}, shuffle=True, seed=0)
    cluster.apply(job("a", 4, 5))
    cluster.apply(job("b", 4, 5))
    cluster.run(lambda c: False, limit=50)
    running = sorted(sum(p["status"]["phase"] == "Running" for p in cluster.list("Pod", **{"job-name": n}))
                     for n in "ab")
    assert running == [3, 3] and not any(j["status"].get("condition") for j in cluster.list("Job"))


class CommitsFirst(Cluster):
    """A mutant gang scheduler: it binds each pod of a job as it finds room, and only then checks the count."""

    def schedule(self):
        saved, self.scheduler = self.scheduler, "pod_at_a_time"
        try:
            super().schedule()
        finally:
            self.scheduler = saved


def partial_placements(cls, seeds=range(30)):
    """Ticks at which some job had some, but not all, of its pods running (no pod ever fails here)."""
    bad = 0
    for seed in seeds:
        rng = random.Random(seed)
        cluster = cls({"n1": 4, "n2": 4, "n3": 4}, scheduler="gang", shuffle=True, seed=seed)
        for i in range(5):
            cluster.apply(job(f"j{i}", rng.choice([2, 3, 4, 6]), rng.randint(2, 6)))
        for _ in range(60):
            cluster.tick()
            for j in cluster.list("Job"):
                n = sum(p["status"]["phase"] == "Running" for p in cluster.list("Pod", **{"job-name": j["metadata"]["name"]}))
                bad += 0 < n < j["spec"]["parallelism"]
    return bad


def test_gang_never_places_part_of_a_job():
    assert partial_placements(Cluster) == 0


def test_the_mutant_that_commits_first_is_caught():
    assert partial_placements(CommitsFirst) > 0


# Preemption and the grace period.

@pytest.mark.parametrize("grace,resumed", [(5, 200), (30, 250)])
def test_a_save_inside_the_grace_period_keeps_the_work(grace, resumed):
    cluster = Cluster({"n1": 3, "n2": 3})
    for name, value in (("low", 0), ("high", 1000)):
        cluster.apply({"apiVersion": "scheduling.k8s.io/v1", "kind": "PriorityClass", "metadata": {"name": name},
                       "value": value})
    train = job("train", 6, 400, EVERY=100, SAVE=20)
    train["spec"]["template"]["spec"].update(priorityClassName="low", terminationGracePeriodSeconds=grace)
    urgent = job("urgent", 2, 50)
    urgent["spec"]["template"]["spec"]["priorityClassName"] = "high"

    def restart_all(c):
        pods = c.list("Pod", **{"job-name": "train"})
        if any(p["status"]["phase"] == "Failed" for p in pods):
            for pod in pods:
                c.delete("Pod", pod["metadata"]["name"])

    cluster.apply(train)
    cluster.run(lambda c: c.get("Job", "train")["status"].get("progress", 0) >= 250, [restart_all])
    cluster.apply(urgent)
    cluster.run(lambda c: c.get("Job", "train")["status"].get("condition"), [restart_all])
    assert any(f"resumed from step {resumed}" in line for line in cluster.events(match="job/train"))
    victims = cluster.events(match="Preempted")
    assert victims and all("pod/train-" in line for line in victims)  # only the low-priority pods are evicted


# The node's part: what a pod's process is given.

def test_the_runner_gets_the_index_and_the_hostname():
    seen = []

    def runner(command, env):
        seen.append((env["JOB_COMPLETION_INDEX"], env["HOSTNAME"], env["WORLD"]))
        return subprocess.Popen(["true"])

    service, train = load(MANIFESTS)
    cluster = Cluster({"n1": 2, "n2": 2}, runner=runner)
    cluster.apply(service)
    cluster.apply(copy.deepcopy(train))
    try:
        cluster.run(lambda c: c.get("Job", "train")["status"].get("condition"), limit=200)
    finally:
        cluster.close()
    assert sorted(seen) == [(str(i), f"train-{i}", "4") for i in range(4)]
    assert cluster.get("Job", "train")["status"]["condition"] == "Complete"


def test_banner():
    assert kubesim.BANNER == "kubesim: a teaching simulator, not Kubernetes"
