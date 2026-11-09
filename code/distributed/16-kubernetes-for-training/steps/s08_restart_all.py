"""Add a checkpoint, and a controller that restarts every pod of the job when one fails, as JobSet does."""
import subprocess
import sys
import tempfile
from pathlib import Path

from lab.kubesim import BANNER, Cluster, load

print(BANNER)
service, job = load(Path("steps/train.yaml").read_text())
env = job["spec"]["template"]["spec"]["containers"][0]["env"]
env[:] = [e for e in env if e["name"] != "PORT"] + [
    {"name": "PORT", "value": "29782"}, {"name": "PACE", "value": "0.05"}, {"name": "TIMEOUT", "value": "3"}]
with tempfile.TemporaryDirectory() as logs:
    env.append({"name": "CKPT", "value": f"{logs}/ckpt.pt"})  # on a cluster: a volume that every pod mounts
    restarts = []

    def restart_all(cluster):
        """When a pod of the job has failed, delete them all: the Job makes a new group, which resumes."""
        pods = cluster.list("Pod", **{"job-name": "train"})
        if any(p["status"]["phase"] == "Failed" for p in pods) and len(restarts) < 3:
            restarts.append(cluster.t)
            print(f"restart {len(restarts)}: deleting the {len(pods)} pods of job train")
            for pod in pods:
                cluster.delete("Pod", pod["metadata"]["name"])

    def runner(command, env):
        """The node's part: run the container's command, here as a process of this machine, its output in a log."""
        command = [sys.executable if word == "python" else word for word in command]
        return subprocess.Popen(command, env=env, stdout=open(f"{logs}/{env['HOSTNAME']}.log", "a"),
                                stderr=subprocess.STDOUT)

    def said(host, text):
        path = Path(f"{logs}/{host}.log")
        return path.exists() and text in path.read_text()

    cluster = Cluster({"node1": 2, "node2": 2, "node3": 2}, runner=runner)
    cluster.apply(service)
    cluster.apply(job)
    try:
        cluster.run(lambda c: all(said(f"train-{i}", "starts at step 0") for i in range(4)), limit=4000)
        cluster.run(lambda c: said("train-0", "saved step 100"), limit=4000)
        cluster.lose_node("node2")
        cluster.run(lambda c: c.get("Job", "train")["status"].get("condition"), [restart_all], limit=4000)
        print(f"job train: {cluster.get('Job', 'train')['status']['condition']}")
    finally:
        cluster.close()
    print("--- log of train-0")
    print(Path(f"{logs}/train-0.log").read_text(), end="")
