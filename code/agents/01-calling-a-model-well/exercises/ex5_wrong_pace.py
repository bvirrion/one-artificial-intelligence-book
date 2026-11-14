"""Exercise 5: s09's job paced at the wrong limit: faster and slower than the server's 120 a minute."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

with redirect_stdout(io.StringIO()):
    s09 = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s09_pace.py"), run_name="ex5")
for pace in (60, 110, 120, 125, 130, 150):
    print(f"paced at {pace}/min:", end=" ")
    s09["run"](s09["backoff"](3), pace=pace)
