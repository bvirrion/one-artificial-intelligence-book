"""A new file: a controller of our own, which keeps WANT pods labelled app=worker, whatever happens to them."""
from lab.kubesim import BANNER, Cluster

WANT = 3


def worker(name):
    return {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": name, "labels": {"app": "worker"}},
            "spec": {"containers": [{"name": "w", "image": "python:3.12", "command": ["sleep", "infinity"]}]}}


def reconcile(cluster):
    """Observe, compare with what is wanted, act; the same lines every tick, whatever happened before."""
    have = [p for p in cluster.list("Pod", app="worker") if p["status"]["phase"] in ("Pending", "Running")]
    for i in range(WANT - len(have)):
        cluster.apply(worker(f"worker-{cluster.t}-{i}"))
    for pod in have[WANT:]:
        cluster.delete("Pod", pod["metadata"]["name"])


print(BANNER)
cluster = Cluster({"node1": 2, "node2": 2})
for t in range(1, 8):
    if t == 3:
        cluster.delete("Pod", "worker-1-0")  # someone deletes a pod by hand
    if t == 5:
        WANT = 2  # the desired state changes
    cluster.tick([reconcile])
    running = sorted(p["metadata"]["name"] for p in cluster.list("Pod", app="worker"))
    print(f"tick {t}: want {WANT}, pods {running}")
