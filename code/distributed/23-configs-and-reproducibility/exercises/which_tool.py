"""Exercise 3: the five changes of the chapter, and which record would have shown each one: the hash of the resolved
config, the hash of the data, the lockfile check, or the variables of the environment. No run is needed."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.configs import check_lock, config_hash  # noqa: E402
from lab.runcache import ROOT  # noqa: E402
from lab.tracker import file_hash  # noqa: E402
from s10_five import CHANGES, setup  # noqa: E402

with tempfile.TemporaryDirectory() as root:
    def records(changes):
        config, env = setup(root, changes)
        return config_hash(config), file_hash([config.data])[:12], tuple(check_lock(ROOT / "requirements.txt")), env

    base = records(())
    print(f"{'change':14s} {'config hash':12s} {'data hash':10s} {'lockfile':9s} variables")
    for changes in [(c,) for c in CHANGES] + [("typo", "team")]:
        seen = ["shows" if a != b else "-" for a, b in zip(records(changes), base, strict=True)]
        print(f"{'+'.join(changes):14s} {seen[0]:12s} {seen[1]:10s} {seen[2]:9s} {seen[3]}")
