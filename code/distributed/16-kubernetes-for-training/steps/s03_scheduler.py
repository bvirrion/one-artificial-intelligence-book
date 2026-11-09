"""A new file: an Indexed Job of four pods on two nodes of three slots, placed one pod at a time."""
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
cluster = Cluster({"node1": 3, "node2": 3})
cluster.apply(job("a", 4, 5))
cluster.run(lambda c: c.get("Job", "a")["status"].get("condition"))
print("\n".join(cluster.events()))
