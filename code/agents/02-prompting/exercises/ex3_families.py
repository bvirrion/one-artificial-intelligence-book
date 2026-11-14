"""Exercise 3: the held-out wording of Book 9 ch. 2, family by family."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

from lab.harness import run
from lab.tasks import REWORDINGS

HERE = Path(__file__).resolve().parents[1]
with redirect_stdout(io.StringIO()):
    s02 = runpy.run_path(str(HERE / "steps" / "s02_rewordings.py"), run_name="exercise")

if __name__ == "__main__":
    v = {f.name: f for f in s02["VARIANTS"]}
    trained = run(s02["suite"], s02["model"]).score(by="family")
    held = run(s02["suite"].replace(format=v["held-out wording"]), s02["model"]).score(by="family")
    for fam, (old, new) in REWORDINGS.items():
        print(f"{fam:12} {old!r:22} {trained[fam].estimate:.3f}   {new!r:34} {held[fam].estimate:.3f}")
