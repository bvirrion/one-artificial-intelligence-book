"""Four jobs in a chain on the stand-in: prepare, then train if it succeeded, then evaluate if training succeeded,
and a report after training whatever happened. Training fails."""
import tempfile
from pathlib import Path

from lab.minislurm import BANNER, Cluster

SCRIPTS = {
    "prepare.sh": "#!/bin/bash\n#SBATCH --ntasks=1\nsleep 1; echo 'data ready'\n",
    "train.sh": "#!/bin/bash\n#SBATCH --ntasks=4\nsleep 1; echo 'a bad batch'; exit 3\n",
    "evaluate.sh": "#!/bin/bash\n#SBATCH --ntasks=1\necho 'evaluated'\n",
    "report.sh": "#!/bin/bash\n#SBATCH --ntasks=1\necho 'report written'\n",
}

print(BANNER)
with tempfile.TemporaryDirectory() as root:
    for name, text in SCRIPTS.items():
        (Path(root) / name).write_text(text)
    cluster = Cluster(root)
    prepare = cluster.sbatch(f"{root}/prepare.sh")
    train = cluster.sbatch(f"{root}/train.sh", dependency=f"afterok:{prepare}")
    cluster.sbatch(f"{root}/evaluate.sh", dependency=f"afterok:{train}")
    cluster.sbatch(f"{root}/report.sh", dependency=f"afterany:{train}")
    cluster.run(until=0.5)
    print(cluster.squeue())
    cluster.run()
    print(cluster.squeue())
    print(cluster.sacct())
