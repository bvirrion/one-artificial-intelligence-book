"""What chapter 9's kernels do, on lab.gpusim, on any machine: the twins equal numpy, the staged
failures fail the way the text says, and the counts the text compares hold. No nvcc needed."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))
from lab.gpusim import BarrierDivergence, Device, MemoryFault  # noqa: E402


def run(path):
    return subprocess.run([sys.executable, path], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout


def test_twins_equal_numpy():
    assert "equals numpy: True" in run("steps/s03_on_gpusim.py")
    out = run("steps/s07_grid2d_gpusim.py")
    assert "elements never written: 0" in out and "equals numpy: True" in out


def test_staged_failures():
    assert run("steps/s05_no_bounds_gpusim.py").startswith("MemoryFault: thread 232 of block 3")
    assert "threads 128-255 exited" in run("steps/s14_divergent_gpusim.py")
    import s12_no_barrier as racy
    dev = Device()
    partial = dev.empty(4)
    c = dev.launch(racy.block_sum, 4, 256, racy.n, racy.x, partial, schedule=7)
    assert c.races > 0


def test_mutants_are_caught():
    """A kernel without the bounds check faults; a tree without barriers races."""
    dev = Device()
    y = dev.zeros(10)

    def unguarded(t, y):
        y[t.blockIdx.x * t.blockDim.x + t.threadIdx.x] = 1.0

    with pytest.raises(MemoryFault):
        dev.launch(unguarded, 1, 32, y)

    def divergent(t, y):
        if t.threadIdx.x < 16:
            yield t.syncthreads()

    with pytest.raises(BarrierDivergence):
        dev.launch(divergent, 1, 32, y)


def test_reductions_agree_and_counts_order():
    from pb_reductions import counts
    c = counts()
    assert c["shuffles"].warp_instructions < c["sequential"].warp_instructions \
        < c["modulo"].warp_instructions < c["strided"].warp_instructions
    assert c["strided"].bank_conflicts > 0 and c["sequential"].bank_conflicts == 0
    assert c["shuffles"].barriers == 4 and c["shuffles"].shuffles == 180
    assert c["modulo"].shared_wavefronts == c["strided"].shared_wavefronts


def test_atomics_order():
    lines = run("exercises/ex7_atomics.py").splitlines()
    assert "1 distinct totals" in lines[0] and "1 distinct totals" not in lines[2]
    assert lines[1].endswith("4 atomics")


def test_shuffle_helper_matches_sum():
    from s16_shuffle_gpusim import block_sum_shfl
    dev = Device()
    host = np.arange(512, dtype=np.float32)
    partial = dev.empty(2)
    dev.launch(block_sum_shfl, 2, 256, 512, dev.array(host), partial)
    assert dev.to_host(partial).tolist() == [host[:256].sum(), host[256:].sum()]
