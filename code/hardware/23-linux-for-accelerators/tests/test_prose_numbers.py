"""The numbers chapter 23's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here. Most steps are measured; the
tests check the quotes and what the prose says of them."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/23-linux-for-accelerators.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
TEX = re.sub(r"\\omnolink\{([^}]*)\}", r"\1", TEX)
SOL = " ".join((ROOT / "parts/hardware/solutions/23-linux-for-accelerators.tex").read_text(
    encoding="utf8").split())


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_read_and_counted():
    assert "base page: 4096 bytes" in out("s01") and "[madvise]" in out("s01")
    assert "leaf 0x18: 0 TLBs described" in out("s02")
    s03 = out("s03")
    assert "reach 8 MiB on 4 KiB pages, 4 GiB on 2 MiB pages" in s03 and "512 MiB 131,072 256 64 and 0.125" in s03
    assert "node0: CPUs 0-21, distances 10" in out("s10")


def test_huge_pages():
    s04 = out("s04")
    assert "4 KiB buffer 0 MiB of 512, 2 MiB buffer 512 MiB of 512" in s04
    rows = dict((m, g) for m, *g in re.findall(r"(\d+) MiB ([\d.]+) ([\d.]+) ([\d.]+) \[([\d.]+), ([\d.]+)\]", s04))
    small, huge, r, lo, hi = rows["512"]
    assert f"take {small}~ns each" in TEX and f"{huge}~ns when it sits" in TEX
    assert f"{r} times faster" in TEX and f"{r} times, [{lo}, {hi}]" in TEX and float(lo) > 1
    assert f"128~MiB huge pages are {rows['128'][2]} times faster" in TEX
    assert f"{rows['8'][2]} and {rows['32'][2]} times faster, with intervals from {rows['8'][3]} and {rows['32'][3]}" in TEX
    s05 = out("s05")
    shared, late, proper = (re.search(rf"{k} +[\d.]+ ns a read, faster ([\d.]+) \[([\d.]+), ([\d.]+)\]; "
                                      rf"huge pages +(\d+) MiB", s05).groups()
                            for k in ("shared mapping", "advised late", "asked properly"))
    assert shared[3] == late[3] == "0" and proper[3] == "256"
    assert float(shared[1]) <= 1 <= float(shared[2]) and float(late[1]) <= 1 <= float(late[2])
    assert f"{shared[0]} and {late[0]} with intervals that hold 1" in TEX and f"{proper[0]} times faster reads" in TEX


def test_faults_and_pinning():
    s06 = out("s06")
    assert "4 KiB pages, pass 1: 134.4 ms, 131,072 page faults" in s06 and "pass 2: 39.4 ms, 0 page faults" in s06
    assert "2 MiB pages, pass 1: 77.2 ms, 256 page faults" in s06
    assert "134.4~ms and 131,072 faults" in TEX and "77.2~ms" in TEX and "134.4~ms and the second 39.4~ms" in SOL
    s07 = out("s07")
    assert "mmap with MAP_POPULATE: 76.4 ms, 131,072 page faults" in s07 and "76.4~ms" in TEX
    s08 = out("s08")
    for how, t in (("alone", "0.400"), ("same-CPU", "0.799"), ("siblings", "0.409"), ("two-cores", "0.414")):
        assert f"{how} median of 5: {t} s" in s08 and t in TEX, how
    s09 = out("s09")
    for case, ms in (("quiet, free", "17.76"), ("quiet, pinned", "17.71"), ("CPU 4 busy, free", "18.13"),
                     ("CPU 4 busy, pinned", "32.91")):
        assert f"{case} {ms} ms" in s09 and ms in TEX, case


def test_oom_and_checklist():
    s11 = out("s11")
    assert "holding 200 MB Finished with result: oom-kill" in s11 and "status=KILL" in s11
    assert "anon-rss:204160kB" in s11 and "204,160~kB" in TEX
    s12 = out("s12")
    assert "swap 8192 MiB" in s12 and "memory limit 4294967296" in s12 and "8~GiB" in TEX
