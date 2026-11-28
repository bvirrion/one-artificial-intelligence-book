import shutil
from pathlib import Path


def prune(root, keep, every):
    """Delete checkpoints, keeping the newest `keep` complete ones, every
    `every`-th step, and the one LATEST names. A directory without COMPLETE
    older than LATEST is a save that died: it goes too."""
    root = Path(root)
    latest = (root / "LATEST").read_text()
    dirs = sorted(root.glob("step-*"))  # zero-padded steps sort in step order
    done = [d for d in dirs if (d / "COMPLETE").exists()]
    keep_names = {d.name for d in done[-keep:]} | {latest}
    for d in dirs:
        if d.name in keep_names:
            continue
        if d in done:
            if int(d.name[5:]) % every == 0:
                continue
            (d / "COMPLETE").unlink()  # first: a half-deleted one is never loaded
            shutil.rmtree(d)
        elif d.name < latest:  # newer and incomplete: a save may still be running
            shutil.rmtree(d)
