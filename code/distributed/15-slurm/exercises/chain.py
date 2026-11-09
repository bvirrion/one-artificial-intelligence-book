"""Exercise 8: the chain of steps/s14_dependency.py with an alert that runs only if training fails."""
import tempfile
from pathlib import Path

from lab.minislurm import BANNER, Cluster

print(BANNER)
with tempfile.TemporaryDirectory() as root:
    bodies = {"train.sh": "exit 3", "evaluate.sh": "echo evaluated", "alert.sh": "echo 'paging: training failed'"}
    for name, body in bodies.items():
        (Path(root) / name).write_text(f"#!/bin/bash\n#SBATCH --ntasks=1\n{body}\n")
    cluster = Cluster(root)
    train = cluster.sbatch(f"{root}/train.sh")
    cluster.sbatch(f"{root}/evaluate.sh", dependency=f"afterok:{train}")
    cluster.sbatch(f"{root}/alert.sh", dependency=f"afternotok:{train}")
    cluster.run()
    cluster.report()
    print(cluster.squeue())
