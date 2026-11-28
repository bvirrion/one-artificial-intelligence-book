"""Each mutant of mutants.py run through the acceptance test: which shapes catch it, and how.
A test that no mutant survives is a test that would have caught these bugs in the kernel."""
import torch
from acceptance import accept
from mutants import MUTANTS, mutant

torch.set_num_threads(1)
for name in MUTANTS:
    failed, worst, n = accept(mutant(name))
    wrong = sum(not diff < 1e-5 for _, diff, _ in failed)
    written = sum(not untouched for *_, untouched in failed)
    verdict = "caught" if failed else "SURVIVES"
    print(f"{name:19s} {verdict}: {len(failed):3d}/{n} shapes fail, {wrong:3d} wrong,"
          f" {written:3d} past the end, max diff {worst:.1e}")
