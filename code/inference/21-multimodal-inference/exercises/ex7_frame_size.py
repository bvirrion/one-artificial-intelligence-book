"""Exercise 7 (measured): step 8's loop with frames of 10, 20 and 40 ms, the work per frame scaled so that each
takes about 45 % of its frame."""
import runpy
from pathlib import Path

import numpy as np

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s08_audio_clock.py"), run_name="exercise")
for frame, n in ((0.010, 475), (0.020, 600), (0.040, 755)):
    st["run"].__globals__["FRAME"], st["run"].__globals__["FRAMES"] = frame, int(10 / frame)
    compute, late = st["run"](st["work"](n))
    print(f"frames of {1000 * frame:2.0f} ms: RTF {compute.mean() / frame:4.2f}, late {np.sum(late > 0):4}"
          f" of {len(late)}, worst {1000 * late.max():5.1f} ms")
