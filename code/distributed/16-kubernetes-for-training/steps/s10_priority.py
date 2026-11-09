"""A new file, simulated: a training gang of low priority, preempted by an urgent job, then restarted whole."""
from lab.kubesim import BANNER, Cluster

CLASSES = [{"apiVersion": "scheduling.k8s.io/v1", "kind": "PriorityClass", "metadata": {"name": name}, "value": value}
           for name, value in (("low", 0), ("high", 1000))]


def job(name, pods, ticks, priority, grace):
    """A gang of `pods`; a save every 100 ticks of progress, and 20 ticks to save when told to stop."""
    container = {"name": "trainer", "image": "python:3.12", "command": ["python", "trainer.py"],
                 "env": [{"name": "TICKS", "value": str(ticks)}, {"name": "EVERY", "value": "100"},
                         {"name": "SAVE", "value": "20"}],
                 "resources": {"requests": {"cpu": "1"}}}
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name},
            "spec": {"completions": pods, "parallelism": pods, "completionMode": "Indexed",
                     "template": {"spec": {"restartPolicy": "Never", "priorityClassName": priority,
                                           "terminationGracePeriodSeconds": grace, "containers": [container]}}}}


def restart_all(cluster):
    """The controller of s08, for every job: one pod failed, so every pod of the job is deleted and made again."""
    for j in cluster.list("Job"):
        pods = cluster.list("Pod", **{"job-name": j["metadata"]["name"]})
        if any(p["status"]["phase"] == "Failed" for p in pods):
            for pod in pods:
                cluster.delete("Pod", pod["metadata"]["name"])


print(BANNER)
for grace in (5, 30):
    cluster = Cluster({"node1": 3, "node2": 3})
    for c in CLASSES:
        cluster.apply(c)
    cluster.apply(job("train", 6, 400, "low", grace))
    cluster.run(lambda c: c.get("Job", "train")["status"].get("progress", 0) >= 250, [restart_all])
    cluster.apply(job("urgent", 2, 50, "high", 30))
    cluster.run(lambda c: c.get("Job", "train")["status"].get("condition"), [restart_all])
    print(f"--- grace period {grace} s, a save needs 20 s (one tick is a second)")
    first = cluster.events(match="Preempted")[0]
    print("\n".join(line for line in cluster.events() if "job/" in line or line == first))
