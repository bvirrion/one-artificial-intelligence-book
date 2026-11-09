"""The same two jobs, placed as gangs: all four pods of a job or none, so one runs and then the other."""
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
cluster = Cluster({"node1": 3, "node2": 3}, scheduler="gang", shuffle=True)
cluster.apply(job("a", 4, 5))
cluster.apply(job("b", 4, 5))
cluster.run(lambda c: all(j["status"].get("condition") for j in c.list("Job")))
print("\n".join(cluster.events(match="job/")))
for j in cluster.list("Job"):
    pods = cluster.list("Pod", **{"job-name": j["metadata"]["name"]})
    print(f"job {j['metadata']['name']}: started at tick {min(p['status']['started'] for p in pods)}, "
          f"{j['status']['condition']}")
