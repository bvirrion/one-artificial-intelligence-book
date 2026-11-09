"""Exercise 8: the timeout trainer, no faults, a timeout below an honest step. Prints what the solution quotes."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s09_timeout.py").read_text(encoding="utf8")
assert "timeout=2.0" in source
assert "RESUMES = {1: 200}" in source
source = source.split("\nassert attempt ==")[0]
source = source.replace("timeout=2.0", "timeout=0.0005").replace("FREEZE = (1, 250)", "FREEZE = (-1, -1)")
# No resume points here: this script shows what the run does, and the assertions would stop it at attempt 1.
exec(source.replace("RESUMES = {1: 200}", "RESUMES = {}").replace("RESUMES.get(attempt, 0)", "start"))
