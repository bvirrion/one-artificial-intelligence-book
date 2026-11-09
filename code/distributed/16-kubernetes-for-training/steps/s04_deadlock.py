"""Two jobs of four pods on six slots, created together and placed one pod at a time: neither can start."""
from lab.kubesim import BANNER, Cluster


def job(name, pods, ticks):
    """A training job: `pods` pods at once, each pod index a rank, `ticks` ticks of work once all are running."""
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name},
            "spec": {"completions": pods, "parallelism": pods, "completionMode": "Indexed",
                     "template": {"spec": {"restartPolicy": "Never", "containers": [{
                         "name": "trainer", "image": "python:3.12", "command": ["python", "trainer.py"],
                         "env": [{"name": "TICKS", "value": str(ticks)}],
                         "resources": {"requests": {"cpu": "1"}}}]}}}}


print(BANNER)
cluster = Cluster({"node1": 3, "node2": 3}, shuffle=True)  # the order in which the eight pods reach the scheduler
cluster.apply(job("a", 4, 5))
cluster.apply(job("b", 4, 5))
cluster.run(lambda c: False, limit=50)
cpu, _ = cluster.free()
print(f"after {cluster.t} ticks: {6 - sum(cpu.values()):g} of 6 slots allocated")
for j in cluster.list("Job"):
    pods = cluster.list("Pod", **{"job-name": j["metadata"]["name"]})
    running = sum(p["status"]["phase"] == "Running" for p in pods)
    print(f"job {j['metadata']['name']}: {running} of 4 pods running, {j['status'].get('progress', 0)} ticks done")
print("\n".join(cluster.events(match="Unschedulable")))
