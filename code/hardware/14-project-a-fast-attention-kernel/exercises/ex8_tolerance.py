"""How tight must the acceptance tolerance be? Each mutant of mutants.py, and the correct
kernel, run on every shape; for each, the number of shapes whose largest difference exceeds a
tolerance of 1e-5, 1e-3, 1e-2 and 1e-1 (a NaN exceeds them all); writes past the end aside."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from acceptance import SHAPES, check  # noqa: E402
from mutants import MUTANTS, mutant  # noqa: E402
from s03_causal import attention  # noqa: E402

torch.set_num_threads(1)
TOLERANCES = (1e-5, 1e-3, 1e-2, 1e-1)
for name, attn in [("correct kernel", attention)] + [(m, mutant(m)) for m in MUTANTS]:
    diffs = [check(attn, shape)[0] for shape in SHAPES]
    over = [sum(not x < tol for x in diffs) for tol in TOLERANCES]
    finite = [x for x in diffs if x == x]
    print(f"{name:20s}: shapes over 1e-5, 1e-3, 1e-2, 1e-1: {over};"
          f" largest finite difference {max(finite):.1e}")
