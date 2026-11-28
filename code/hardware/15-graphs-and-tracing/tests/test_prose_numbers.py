"""The numbers chapter 15's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/15-graphs-and-tracing.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def both(in_output, in_tex, stem):
    assert in_output in out(stem), (stem, in_output)
    assert in_tex in TEX, in_tex


def test_exact():
    both("one block, one forward: 30 calls of 13 kinds", "Thirty calls", "s01")
    both("linear 6 transpose 5 __get__ 4 view 3", "six linear maps, five transposes", "s01")
    both("whole block: TypeError: slice indices", "\\texttt{self.future[:T, :T]}", "s02")
    both("torch.where: 7 nodes", "traces to 7 nodes", "s04")
    both("python: tensor([-2., -3., -4.]) trace: tensor([-2., -4., -6.])", "the trace still doubles",
         "s05")
    both("43 nodes, 28 operations", "28 ATen operations", "s06")
    both("inputs: {'PARAMETER': 12, 'BUFFER': 1, 'USER_INPUT': 1}", "12 parameters", "s06")
    both("length 128: AssertionError: Guard failed: x.size()[1] != 128",
         "\\texttt{Guard failed: x.size()[1] != 128}", "s06")
    both("numpy_call: 1 graphs, 0 breaks, 4 operations", "the graph has four operations", "s07")
    both("clean : 1 graphs, 0 breaks, 3 operations", "one graph of three operations", "s07")
    both("recompile limit: 8", "holds 8 graphs", "s10")
    assert out("s10").count("ran eagerly") == 4 and "T 16 again: ran a graph" in out("s10")
    both("traced : 9 nodes", "from 9 nodes to 5", "s11")
    both("after cse : 5 nodes, output unchanged: True", "CSE merges them", "s11")
    both("s11's dce : tensor([2., 4.])", "$2, 4$ instead of $4, 6$", "s12")
    both("fx's own : tensor([2., 4.])", "fx's own \\texttt{eliminate\\_dead\\_code} removes it too",
         "s12")


def test_measured():
    s08 = out("s08")
    assert "chain : 1 graphs cut : 2 graphs cut_in_loop: 0 graphs" in s08
    for phrase in ("eager 16.4, whole 9.9, cut 19.2", "eager 233.0, whole 22.3, cut 45.7, cut in loop 230.2",
                   "cut / whole: 2.04", "eager / whole: 10.17", "eager / whole: 1.65", "cut / whole: 1.88"):
        assert phrase in s08, phrase
    for phrase in ("230.2~ms against 233.0", "45.7~ms, 2.04 times", "9.9~$\\mu$s against eager's 16.4",
                   "1.65 times faster", "10.17 times"):
        assert phrase in TEX, phrase
    s09 = out("s09")
    assert "first call 7635.8 ms" in s09 and "first call 6575.2 ms" in s09
    assert s09.count("graphs so far 2") == 11
    assert "7.6~s" in TEX and "6.6~s" in TEX and "14.2~s" in TEX
