"""A new file: every run writes its resolved versions as a lockfile, and a rerun installs exactly those. Then a
monorepo's answer: one version of everything, at head, and every consumer's test run before a change merges."""
import tempfile
from pathlib import Path

from lab.configs import read_lock
from shared import TEAMS, WEEK1, WEEK2, run

with tempfile.TemporaryDirectory() as tmp:
    for team in TEAMS:
        chosen, before = run(WEEK1, team)
        lock = Path(tmp) / f"{team}.lock"
        lock.write_text("".join(f"{name}=={version}\n" for name, version in sorted(chosen.items())))
        pins = read_lock(lock)
        _, after = run(WEEK2, team, [f"{name}=={version}" for name, version in pins.items()])
        print(f"{team:6s} lock {lock.read_text().split()}: week 1 {before:.4f}, week 2 from the lock {after:.4f}")

yanked = {"common": {"1.5": WEEK2["common"]["1.5"]}, "evalkit": WEEK2["evalkit"]}  # 1.3 and 1.4 withdrawn
try:
    run(yanked, "search")
except ValueError as e:
    print(f"search, after common 1.3 and 1.4 are withdrawn: ValueError: {e}")

golden = {team: run(WEEK1, team)[1] for team in TEAMS}  # each team's test: its score, to 1e-3
head = {name: dict([max(versions.items(), key=lambda kv: tuple(map(int, kv[0].split("."))))])
        for name, versions in WEEK2.items()}  # the monorepo with the change applied: one version of each, at head
failing = [team for team in TEAMS if abs(run(head, team, ["common", "evalkit"])[1] - golden[team]) > 1e-3]
print(f"monorepo, the change to common's split before it merges: tests of {failing} fail")
