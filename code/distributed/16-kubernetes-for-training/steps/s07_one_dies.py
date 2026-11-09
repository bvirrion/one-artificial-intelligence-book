"""The same job, slowed down; then node2 stops answering, and the Job controller replaces its pods one by one."""
import subprocess
import sys
import tempfile
from pathlib import Path

from lab.kubesim import BANNER, POLL, Cluster, load

print(BANNER)
service, job = load(Path("steps/train.yaml").read_text())
env = job["spec"]["template"]["spec"]["containers"][0]["env"]
env[:] = [e for e in env if e["name"] != "PORT"] + [
    {"name": "PORT", "value": "29781"}, {"name": "PACE", "value": "0.05"}, {"name": "TIMEOUT", "value": "3"}]
with tempfile.TemporaryDirectory() as logs:

    def runner(command, env):
        """The node's part: run the container's command, here as a process of this machine, its output in a log."""
        command = [sys.executable if word == "python" else word for word in command]
        return subprocess.Popen(command, env=env, stdout=open(f"{logs}/{env['HOSTNAME']}.log", "a"),
                                stderr=subprocess.STDOUT)

    def said(host, text):
        path = Path(f"{logs}/{host}.log")
        return path.exists() and text in path.read_text()

    def pods_of(index):
        """The pods made for one index, oldest first."""
        return [p for p in cluster.list("Pod", **{"job-name": "train"})
                if p["metadata"]["name"].startswith(f"train-{index}-")]

    cluster = Cluster({"node1": 2, "node2": 2, "node3": 2}, runner=runner)
    cluster.apply(service)
    cluster.apply(job)
    try:
        cluster.run(lambda c: all(said(f"train-{i}", "starts at step 0") for i in range(4)), limit=4000)
        cluster.run(lambda c: False, limit=20)  # a second of training
        lost = cluster.t
        cluster.lose_node("node2")
        cluster.run(lambda c: all(pods_of(i)[0]["status"]["phase"] == "Failed" for i in (0, 1)), limit=400)
        print(f"{(cluster.t - lost) * POLL:.0f} s after node2 was lost:")
        for index, shown in ((0, 1), (1, 1), (2, 2), (3, 2)):  # the first pods, and the replacements on node3
            for pod in pods_of(index)[:shown]:
                s = pod["status"]
                print(f"  {pod['metadata']['name']} on {s['node']}: {s['phase']}, {s.get('reason', 'still waiting')}")
    finally:
        cluster.close()
    for i in (0, 1, 2):
        print(f"--- log of train-{i}")
        print(Path(f"{logs}/train-{i}.log").read_text(), end="")
