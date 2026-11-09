"""Every number the solutions print, recomputed along the printed path, and the scripts' outputs they quote."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/05-sharding-in-jax.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links


def script(name, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name), *args], capture_output=True, text=True, check=True,
                          cwd=HERE, env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout


def ring(m, g):
    return 2 * (g - 1) * m // g


def test_exercise_2():
    assert 256 * 4 == 1_024 and (16 * 32 + 32 + 32 + 1) * 4 == 2_308 and 2_308 + 128 * 4 == 2_820
    assert (ring(4_612, 4), ring(1_024, 4), ring(2_820, 2)) == (6_918, 1_536, 2_820)
    assert "$577 \\times 4 = 2\\,308$ bytes" in SOL and "= 6\\,918$" in SOL and "= 1\\,536$" in SOL


def test_exercise_4():
    text = script("uneven.py")
    assert text.count("should be divisible by 4, but it is equal to 6") == 2
    assert "constrained inside jit: [120. 132. 144. 156.] expected [120. 132. 144. 156.]" in text
    assert "f32[8,4]{1,0} pad(" in text and "padding=0_2x0_0" in text and "dynamic_slice_sizes={2,4}" in text
    assert "constrained as the output: PartitionSpec() [(6, 4), (6, 4), (6, 4), (6, 4)]" in text
    assert "pads the 6 rows to 8 with zeros" in SOL and "comes back replicated, $6 \\times 4$ on every device" in SOL


def test_exercise_5():
    lines = script("propagation.py").splitlines()
    whole = {int(re.search(r"w = +(\d+)", line).group(1)): line.split("B whole ")[1] for line in lines if line.startswith("w =")}
    assert all("all-gather f32[8,12]" in whole[w] for w in (64, 16, 12))
    assert all("all-reduce" in whole[w] and "all-gather" not in whole[w] for w in (8, 6, 4, 1))
    assert all("B not placed ['all-reduce" in line for line in lines if line.startswith("w ="))
    assert lines[-1].endswith("the program asks for it as PartitionSpec('x',)")
    assert 8 * 12 * 4 == 384 == 32 * 12 and 2 * 32 * 8 == 512
    assert "for widths 64, 16 and 12" in SOL and "for 8, 6, 4 and 1" in SOL and "$2 \\times 256 = 512$ against $384$" in SOL


def test_exercise_7():
    rows = {}
    for line in script("meshes.py").splitlines()[1:]:
        n = [int(v.replace(",", "")) for v in re.findall(r"[\d,]+", line)]
        rows[n[0], n[1]] = n[3], n[5]
    for d, m in rows:
        for n, got in zip((256, 4_096), rows[d, m], strict=True):
            out = ring(4 * n // d, m) if m > 1 else 0
            grads = ring(4 * 1_152 // m + 4, d) if d > 1 else 0
            assert out + grads == got
    assert [rows[k][0] for k in sorted(rows, reverse=True)] == [8_071, 3_718, 1_924, 1_792]
    assert [rows[k][1] for k in sorted(rows, reverse=True)] == [8_071, 7_558, 13_444, 28_672]
    assert 8_071 - ring(4 * 576 + 4, 4) == 4_609 and ring(4 * 1_024, 2) == 4_096
    assert "a saving of $4\\,609$ bytes" in SOL and "$8\\,071$, $7\\,558$, $13\\,444$ and $28\\,672$" in SOL


def test_weekend_problem():
    text = script("square_root.py", "4", "8", "16", "64", "256")
    found = {int(m.group(1)): (int(m.group(2).replace(",", "")), int(m.group(3).replace(",", "")))
             for m in re.finditer(r"^ +(\d+) +\d+ x \d+ +([\d,]+) +([\d,]+)", text, re.M)}
    n2 = 4 * 256 ** 2
    for p, (one, two) in found.items():
        a = max(d for d in range(1, math.isqrt(p) + 1) if p % d == 0)
        assert one == n2 * (p - 1) // p and two == n2 * (a + p // a - 2) // p
    assert found == {4: (196_608, 131_072), 8: (229_376, 131_072), 16: (245_760, 98_304), 64: (258_048, 57_344),
                     256: (261_120, 30_720)}
    assert "all-gather f32[256,128] in groups of 2; all-gather f32[128,256] in groups of 2" in text
    assert "all-gather f32[256,64] in groups of 2; all-gather f32[128,256] in groups of 4" in text
    for p in (4, 16, 64, 256):
        r = math.isqrt(p)
        assert abs((p - 1) / (2 * (r - 1)) - (r + 1) / 2) < 1e-12
    assert "$196\\,608$ against $131\\,072$ bytes, a ratio of 1.50" in SOL and "at 256, $261\\,120$ and $30\\,720$, 8.50" in SOL
    assert "$131\\,072$ bytes against $229\\,376$, 1.75" in SOL


def test_exercise_6():
    text = script("pinned_out.py")
    assert "free outputs, step 1: W1 in as PartitionSpec(), 70,148 bytes" in text
    assert "free outputs, step 2: W1 in as PartitionSpec('x',), 131,588 bytes" in text
    assert text.count("outputs fixed whole, step") == 2 and text.count("W1 in as PartitionSpec(), 74,244 bytes") == 2
    assert "all-gather f32[16,64], all-gather f32[256,64]" in text
    assert 70_148 + 16 * 64 * 4 == 74_244 and round(74_244 / 4_612) == 16 and 256 * 64 * 4 == 65_536
    assert "$70\\,148 + 4\\,096 = 74\\,244$" in SOL and "16 times the data map's $4\\,612$ bytes" in SOL


def test_exercise_8():
    lines = script("collective_budget.py").splitlines()
    assert lines == ["budget 4,612, batch by rows: pass, 4,612 then 4,612 bytes",
                     "budget 4,612, batch by features: FAIL, 70,148 then 131,588 bytes, over the budget of 4,612",
                     "budget 80,000, batch by rows: pass, 4,612 then 4,612 bytes",
                     "budget 80,000, batch by features: FAIL, 70,148 then 131,588 bytes, over the budget of 80,000"]
    assert 70_148 <= 80_000 < 131_588 and "budget of $80\\,000$ bytes" in SOL
