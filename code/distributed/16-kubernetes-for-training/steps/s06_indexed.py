"""A new file: the manifests of train.yaml applied, each pod a real process that runs steps/pod_trainer.py."""
import subprocess
import sys
import tempfile
from pathlib import Path

from lab.kubesim import BANNER, Cluster

print(BANNER)
with tempfile.TemporaryDirectory() as logs:

    def runner(command, env):
        """The node's part: run the container's command, here as a process of this machine, its output in a log."""
        command = [sys.executable if word == "python" else word for word in command]
        return subprocess.Popen(command, env=env, stdout=open(f"{logs}/{env['HOSTNAME']}.log", "a"),
                                stderr=subprocess.STDOUT)

    cluster = Cluster({"node1": 2, "node2": 2, "node3": 2}, runner=runner)
    cluster.apply(Path("steps/train.yaml").read_text())
    try:
        cluster.run(lambda c: c.get("Job", "train")["status"].get("condition"), limit=4000)
    finally:
        cluster.close()
    print(f"job train: {cluster.get('Job', 'train')['status']['condition']}")
    for i in range(4):
        print(f"--- log of train-{i}")
        print(Path(f"{logs}/train-{i}.log").read_text(), end="")
