"""Exercise 4: gangs of four on seven slots, with a minimum count of 4 and of 3."""
from jobs import job
from lab.kubesim import Cluster

for min_count in (4, 3):
    cluster = Cluster({"node1": 3, "node2": 4}, scheduler="gang", min_count=min_count)
    cluster.apply(job("a", 4, 5))
    cluster.apply(job("b", 4, 5))
    idle = 0
    while not all(j["status"].get("condition") for j in cluster.list("Job")) and cluster.t < 50:
        cluster.tick()
        held = sum(p["status"]["phase"] == "Running" for p in cluster.list("Pod", **{"job-name": "b"}))
        idle += held if held < 4 else 0  # b's pods hold slots while b cannot run
    starts = sorted(p["status"]["started"] for p in cluster.list("Pod", **{"job-name": "b"}))
    print(f"minimum count {min_count}: b's pods placed at ticks {starts}, both done at tick {cluster.t}, "
          f"{idle} slot-ticks held by b without running")
