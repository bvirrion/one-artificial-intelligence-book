"""Exercise 3: two controllers of the same pods, one wanting three and one wanting four."""
from lab.kubesim import Cluster


def keeper(want, mine):
    def reconcile(cluster):
        have = [p for p in cluster.list("Pod", app="worker") if p["status"]["phase"] in ("Pending", "Running")]
        for i in range(want - len(have)):
            cluster.apply({"apiVersion": "v1", "kind": "Pod",
                           "metadata": {"name": f"{mine}-{cluster.t}-{i}", "labels": {"app": "worker"}},
                           "spec": {"containers": [{"name": "w", "image": "python:3.12", "command": ["sleep", "1d"]}]}})
        for pod in have[want:]:
            cluster.delete("Pod", pod["metadata"]["name"])
    return reconcile


cluster = Cluster({"node1": 4, "node2": 4})
made = deleted = 0
for t in range(1, 11):
    before = {p["metadata"]["name"] for p in cluster.list("Pod")}
    cluster.tick([keeper(3, "x"), keeper(4, "y")])
    after = {p["metadata"]["name"] for p in cluster.list("Pod")}
    made, deleted = made + len(after - before), deleted + len(before - after)
    print(f"tick {t:>2}: {len(after)} pods {sorted(after)}")
print(f"in 10 ticks: {made} pods made, {deleted} deleted")
