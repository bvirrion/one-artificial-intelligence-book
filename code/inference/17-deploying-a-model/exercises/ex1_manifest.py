"""Which parts of the release differ between v1 and v2, and what a canary's dashboard would compare."""
import runpy
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
s01 = runpy.run_path(str(STEPS / "s01_artefact.py"), run_name="exercise")
v1, v2 = s01["release"]("small", "v1"), s01["release"]("base", "v2")
same = [k for k in v1 if v1[k] == v2[k]]
print("differ:", ", ".join(k for k in v1 if v1[k] != v2[k]))
print("the same:", ", ".join(same))
