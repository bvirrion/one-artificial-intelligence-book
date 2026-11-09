"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import contextlib
import importlib.util
import io
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/01-state-space-search.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("looks at 278 of the 298 free cells and pays 38", "s07_ucs", "steps: 38  cost: 38  expanded: 278"),
    ("looks at 278 of the 298 free cells", "s01_maze", "free cells: 298"),
    ("looks at 162 cells and also pays 38", "s08_astar", "steps: 38  cost: 38  expanded: 162"),
    ("looks at only 60 cells and pays 54", "s10_inflated", "steps: 34  cost: 54  expanded: 60"),
    ("96 steps against 32, though it expanded only 97 cells against 282", "s03_dfs", "steps: 96  expanded: 97"),
    ("96 steps against 32, though it expanded only 97 cells against 282", "s02_bfs", "steps: 32  expanded: 282"),
    ("which is the 8\\,334 after 100\\,000 expansions", "s05_under_timeout", "expanded 100000  frontier 8334"),
    ("Exit code 124", "s05_under_timeout", "exit code: 124"),
    ("32 steps, cost 52", "s06_mud", "steps: 32  cost: 52  expanded: 282"),
    ("Breadth first pays 48 percent over the odds", "s09_table", "breadth first             590            1.479"),
    ("almost three times the optimum and over six", "s09_table", "depth first               150            2.985        6.364"),
    ("expands 71 percent as many cells", "s09_table", "A*                        412"),
    ("cuts the work to 37 percent for 2.6 percent more cost", "s11_weighted", "1.5            154       1.026"),
    ("The worst ratio on our mazes was 1.636", "s11_weighted", "10             67       1.250        1.636"),
    ("With the closed set, cost 9. With reopening, cost 7", "s12_closed_set", "reopen=False  cost 9"),
    ("0 wrong of 1\\,000. The closed set: 47. Three times the exact cost: 194", "s13_property", "same, closed set                    47"),
    ("0 wrong of 1\\,000. The closed set: 47. Three times the exact cost: 194", "s13_property", "3 times the exact cost             194"),
    ("from 14.5 expansions at $h = 0$ down to 4.3", "s13_property", "exact cost                           0            4.3                     14.5"),
    ("takes about 165 bytes per stored state", "s14_memory", "about 165 bytes"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_cells_forced_on_the_mud_maze():
    spec = importlib.util.spec_from_file_location("mud_bounds", HERE / "exercises" / "mud_bounds.py")
    m = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(m)
    c = m.counts()
    assert (c["below"], c["left of the pool"], c["expanded"], c["expanded below"], c["expanded equal"]) == (80, 78, 162, 80, 82)
    assert "80 cells have $f$ below 38, and 78 of them lie to the left of the pool" in TEX
    assert "The other 82 expansions all have $f$ exactly 38" in TEX


def test_the_arithmetic_of_the_priority_argument():
    for w, floor, mud, side, mud_total, climb in ((1, 0, 4, 2, 20, 8), (3, -2, 2, 4, 10, 16)):
        assert (1 - w, 5 - w, 1 + w) == (floor, mud, side)
        assert 5 * mud == mud_total and 4 * side == climb
    assert "the mud adds 10 and the climb adds 16" in TEX
    assert round(100 * (54 / 38 - 1)) == 42 and round(100 * (1 - 162 / 278)) == 42
