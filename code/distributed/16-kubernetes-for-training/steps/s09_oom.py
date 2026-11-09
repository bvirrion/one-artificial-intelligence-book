"""A new file, simulated: a pod whose memory peaks above its limit, killed and replaced until the Job gives up."""
from lab.kubesim import BANNER, Cluster


def job(limit):
    """One pod that works for 10 ticks and reaches 3 GiB at its fourth; requests 1 GiB, may not exceed `limit`."""
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": "embed"},
            "spec": {"backoffLimit": 2, "template": {"spec": {"restartPolicy": "Never", "containers": [{
                "name": "embed", "image": "python:3.12", "command": ["python", "embed.py"],
                "env": [{"name": "TICKS", "value": "10"}, {"name": "MEMORY_PEAK", "value": "3Gi"},
                        {"name": "PEAK_AT", "value": "4"}],
                "resources": {"requests": {"cpu": "1", "memory": "1Gi"}, "limits": {"memory": limit}}}]}}}}


print(BANNER)
for limit in ("2Gi", "4Gi"):
    cluster = Cluster({"node1": 4}, memory={"node1": 16})
    cluster.apply(job(limit))
    cluster.run(lambda c: c.get("Job", "embed")["status"].get("condition"))
    print(f"--- limit {limit}, peak 3Gi")
    print("\n".join(line for line in cluster.events() if "Failed" in line or "job/" in line and "resumed" not in line))
