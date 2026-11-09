"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
s08 is measured (MEASURED.txt): its shape is checked, not its count."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


TEX = plain("parts/distributed/24-testing-ml-code.tex")


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("Both pass.", "s01_shape", "shape test on the model with no mask: passed"),
    ("Ten bugs, none caught.", "s02_mutants", "caught 0 of 10"),
    ("Seven of ten caught; three bugs survive.", "s03_invariants", "caught 7 of 10"),
    ("The differential test catches the forgotten scale, which nothing else does", "s03_invariants",
     "scores not scaled             caught by test_attention_matches_reference\n"),
    ("misses the heads cut wrongly", "s03_invariants", "heads split wrongly           caught by test_causal\n"),
    ("Three survive: the lost residual, the ignored positions and the gradients never cleared", "s03_invariants",
     "no residual around attention  survives"),
    ("Three survive: the lost residual, the ignored positions and the gradients never cleared", "s03_invariants",
     "positions ignored             survives"),
    ("Three survive: the lost residual, the ignored positions and the gradients never cleared", "s03_invariants",
     "gradients never cleared       survives"),
    ("the shifted-targets test catches the loop that teaches copying", "s03_invariants",
     "targets not shifted           caught by test_shifted"),
    ("The property catches the ignored positions", "s04_properties",
     "positions ignored             fails at (2, 14, 1, 8), shrinks to (1, 2, 1, 2)"),
    ("two positions, and two heads for the heads cut wrongly", "s04_properties",
     "heads split wrongly           fails at (3, 16, 2, 8), shrinks to (1, 2, 2, 2)"),
    ("Four ranks, one set of weights.", "s05_multi", "['e3ca564c914f', 'e3ca564c914f', 'e3ca564c914f', 'e3ca564c914f']"),
    ("After five seconds all four ranks are alive and waiting", "s06_hang",
     "after 5 s rank 0 is still waiting; ranks alive: [0, 1, 2, 3]"),
    ("rank 0's wait ends in \\texttt{PeerLost: timed out}", "s07_fixture", "rank 0 says: lab.ddp.PeerLost: timed out"),
    ("ranks 1 and 2 see rank 0 go and fail in turn, and the helper kills rank 3", "s07_fixture",
     "exit codes of ranks 0-2 [1, 1, 1], rank 3 alive"),
    ("no process is left behind", "s07_fixture", "processes left: []"),
    ("within one part in a million, both pass", "s09_digits",
     "default sum 162.1558730599536    exact golden fails; golden within 1e-6 passes"),
    ("The exact golden test passes on one set of kernels", "s09_digits",
     "avx2    sum 162.15583779399458   exact golden passes"),
    ("seven tests of chapter~14 are reference tests, and CI runs the other thirty", "s10_tiers",
     "CI, without reference  30/37 tests collected (7 deselected)"),
    ("The exact resume ends with the weights of the run never killed", "s11_fault_tests",
     "exact: straight (0, 'be16a1f7e2a4'), killed (-9, ''), resumed (0, 'be16a1f7e2a4')"),
    ("the resume from zero does not", "s11_fault_tests", "from_zero: failed: the resumed run is not the run that was killed"),
    ("only the count gives it away", "s12_data", "test_token_range (sample-00000.bin: 40000 ids, largest 255)"),
    ("Each defect is caught by the test written for it, and by no other", "s12_data",
     "one byte flipped       14 shards; test_checksums (changed since written: ['sample-00001.bin'])"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_the_derived_numbers():
    a, b = (float(x) for x in re.findall(r"sum (\S+)", out("s09_digits")))
    assert 1e-7 < abs(a - b) / a < 1e-6 and "agree to six significant digits" in TEX
    assert round(1 - 0.999 ** 1000, 3) == 0.632 and "more than six runs in ten" in TEX
    assert "uint8" in TEX and 255 < 512


def test_the_measured_flake_has_its_shape():
    text = out("s08_flake")
    clock = int(re.search(r"test_by_the_clock: failed (\d+) of 30 runs", text).group(1))
    assert 0 < clock <= 30 and "test_the_property: failed 0 of 30 runs" in text
    assert "Measured on a laptop: the clock fails some of the runs" in TEX
