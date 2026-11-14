"""Exercise 6: s11's client with a 5 s timeout per attempt and deadlines of 6, 12 and 24 s: the longest request
against the deadline, and the bound deadline + timeout."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

with redirect_stdout(io.StringIO()):
    s11 = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s11_deadline.py"), run_name="ex6")
for deadline in (6, 12, 24):
    s11["trial"](5, deadline)
    print(f"  bound deadline + timeout = {deadline + 5} s")
s11["trial"](5, 12, p_stall=0.5)
