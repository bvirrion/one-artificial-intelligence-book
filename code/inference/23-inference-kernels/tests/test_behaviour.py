"""What chapter 23's steps claim, where it does not depend on the machine's speed: a float32 sum's order changes it,
and eight lanes give the reordered build's digits; the hand-written kernels compute those digits; dispatch picks the
kernel the processor reports; a binary built for AVX-512 dies with SIGILL exactly where the processor lacks it; both
cache layouts give the same scores; the threads give the same rows; the GELU switch runs end to end on an untrained
model of BASE's shape. C++ is compiled into tmp_path; the tests skip without g++ or without AVX2."""
import io
import runpy
import shutil
import subprocess
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
from lab.export import export_weights, latency_model

CHAPTER = Path(__file__).resolve().parents[1]
STEPS = CHAPTER / "steps"
HEADER = CHAPTER.parents[1] / "lab" / "engine" / "forward.hpp"
FLAGS = Path("/proc/cpuinfo").read_text().split() if Path("/proc/cpuinfo").exists() else []
needs_gcc = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")
needs_avx2 = pytest.mark.skipif("avx2" not in FLAGS or "fma" not in FLAGS, reason="no AVX2 and FMA")


def compiled(name, tmp, replace=None, flags=("-O2",)):
    source = (STEPS / name).read_text(encoding="utf8").replace("../../../lab/engine/forward.hpp", str(HEADER))
    for old, new in (replace or {}).items():
        assert old in source, old
        source = source.replace(old, new)
    (tmp / name).write_text(source, encoding="utf8")
    exe = tmp / name.removesuffix(".cpp")
    subprocess.run(["g++", "-std=c++20", *flags, "-o", str(exe), str(tmp / name)], check=True)
    return subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=300).stdout


def test_order_changes_a_float32_sum():
    with redirect_stdout(io.StringIO()):
        st = runpy.run_path(str(STEPS / "s04_order.py"), run_name="test")
    values = np.array([1e8, 1.0, -1e8, 1.0], dtype=np.float32)
    assert st["in_order"](values) == np.float32(1.0)  # the first 1 is lost against 1e8
    assert st["lanes"](values, 2) == np.float32(2.0)  # lanes 1e8 - 1e8 and 1 + 1: both ones kept
    assert st["lanes"](values, 1) == st["in_order"](values)


@needs_gcc
@needs_avx2
def test_kernels_give_the_lane_digits(tmp_path):
    out = compiled("s05_intrinsics.cpp", tmp_path, {"r < 100000": "r < 10"})
    dots = {line[:10].strip(): line.split("dot ")[-1] for line in out.splitlines()}
    assert dots == {"plain": "17.0542316", "eight sums": "17.0542526", "avx2 fma": "17.0542526"}


@needs_gcc
@needs_avx2
def test_dispatch_picks_what_the_processor_reports(tmp_path):
    first, second = compiled("s07_dispatch.cpp", tmp_path, {"r < 100000": "r < 10"}).splitlines()
    assert first == f"avx2 1, fma 1, avx512f {int('avx512f' in FLAGS)}"
    assert second.startswith("picked avx2 fma:") and second.endswith("dot 17.0542526")


@needs_gcc
def test_avx512_binary_dies_exactly_without_avx512(tmp_path):
    if "avx512f" in FLAGS:
        # The step is written for a processor without AVX-512 (the laptop's): here the binary runs, and its exit
        # status is not a signal. Build the step's program alone and check that it computes the dot.
        src = (STEPS / "s06_sigill.sh").read_text().split("<<'CPP'\n")[1].split("\nCPP\n")[0]
        (tmp_path / "wide.cpp").write_text(src + "\n")
        subprocess.run(["g++", "-O2", "-mavx512f", "-o", str(tmp_path / "wide"), str(tmp_path / "wide.cpp")], check=True)
        assert subprocess.run([str(tmp_path / "wide")], capture_output=True, text=True, check=True).stdout == "dot 16.0\n"
        return
    out = subprocess.run(["bash", str(STEPS / "s06_sigill.sh")], cwd=CHAPTER, capture_output=True, text=True,
                         check=True, timeout=120).stdout
    assert out.splitlines()[-1] == "exit status 132: signal 4, SIGILL"


@needs_gcc
def test_layouts_give_the_same_scores(tmp_path):
    main = (STEPS / "s08_layout.cpp").read_text(encoding="utf8").split("int main() {")[0]
    check = main + """int main() {
    std::vector<float> kt(size_t(H) * T * D), kh(kt.size()), q(H * D), a(H * T), b(H * T);
    for (size_t h = 0; h < H; h++)
        for (size_t t = 0; t < T; t++)
            for (size_t i = 0; i < D; i++)
                kt[(t * H + h) * D + i] = kh[(h * T + t) * D + i] = 0.001f * ((h * 7 + t * 3 + i) % 101);
    for (int i = 0; i < H * D; i++) q[i] = 0.01f * (i % 7);
    token_major(kt, q, a.data()), head_major(kh, q, b.data());
    std::printf("%d\\n", a == b);
}
"""
    (tmp_path / "check.cpp").write_text(check.replace("T = 4096", "T = 64"), encoding="utf8")
    subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(tmp_path / "check"), str(tmp_path / "check.cpp")],
                   check=True)
    assert subprocess.run([str(tmp_path / "check")], capture_output=True, text=True).stdout == "1\n"


@needs_gcc
@needs_avx2
def test_threads_and_batches_give_the_same_rows(tmp_path):
    out = compiled("s10_threads.cpp", tmp_path, {"r < 20": "r < 1"})
    assert len({line.split("y[7] ")[1] for line in out.splitlines()}) == 1
    out = compiled("s09_batch.cpp", tmp_path, {"r < 10": "r < 1"})
    assert [line.split(":")[0] for line in out.splitlines()] == [f"batch {b:2}" for b in (1, 2, 4, 8, 16)]


@needs_gcc
def test_gelu_switch_on_an_untrained_model(tmp_path):
    weights = export_weights(latency_model(), tmp_path / "latency.oaiw")
    path = {"../../../.lab-cache/engine/base.oaiw": str(weights)}
    lines = compiled("s11_gelu.cpp", tmp_path, path).splitlines()
    changed = int(lines[-1].split()[0])
    assert lines[-1].endswith("of 15 continuations changed by the tanh GELU") and len(lines) == changed + 1
    last = compiled("s12_margin.cpp", tmp_path, path).splitlines()[-1]
    change = float(last.split("change ")[1].split(";")[0])
    assert last.startswith("largest logit change") and 0 < change < 0.1
