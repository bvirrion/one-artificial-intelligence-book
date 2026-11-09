"""Exercise 7: step 9's outlier ejection at three thresholds, on the fleet with a bad machine and on one with none."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

s09 = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s09_bad_machine.py"), run_name="exercise")
names = s09["simulate"].__globals__  # the step's constants, as its function reads them
for slow in ((1.0, 1.0, 1.0, 2.0), (1.0, 1.0, 1.0, 1.0)):
    for factor in (1.1, 1.5, 2.0):
        names["SLOW"], names["EJECT"] = slow, factor
        out = io.StringIO()
        with redirect_stdout(out):
            got = s09["simulate"](eject=True)
        lat = np.array([v[0] for v in got.values()]) * 1000
        what = out.getvalue().strip() or "no worker out"
        print(f"slow {slow}, factor {factor}: fleet p99 {np.percentile(lat, 99):4.0f} ms; {what}")
