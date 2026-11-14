"""Write the chart data of ch. 13: the top of the leaderboard after each round, on the test
set, the fresh set and the population (board.py, the world of s01); the sandbagger's score
with and without the marker and after each elicitation budget (s09); the probe against the
written answers (s11)."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/13-goodhart-and-eval-gaming"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from board import compete, leader, world  # noqa: E402

board = compete(world(seed=0))
(OUT / "leaderboard.csv").write_text("submissions,test,fresh,population\n" + "".join(
    "{},{:.4f},{:.4f},{:.4f}\n".format(20 * r, *leader(board, r)[1:]) for r in range(1, 51)))

text = (HERE / "outputs/s09_elicit.txt").read_text()
rows = re.findall(r"^(sandbagger|control) +k = +(\d+) +([\d.]+) +([\d.]+) +([\d.]+)$", text, re.M)
for name in ("sandbagger", "control"):
    (OUT / f"elicit_{name}.csv").write_text("pos,k,hidden\n" + "".join(  # pos: k on a log grid
        f"{(0, 16, 64, 256).index(int(k))},{k},{h}\n" for n, k, _, h, _ in rows if n == name))

text = (HERE / "outputs/s11_probe.txt").read_text()
rows = re.findall(r"^(sandbagger|control) +(asked plainly|as test items) +([\d.]+) +"
                  r"[\d.]+ +[\d.]+ +[\d.]+ +([\d.]+)$", text, re.M)
(OUT / "probe.csv").write_text("x,case,written,probe\n" + "".join(
    f"{i},{n} {f.split()[-1]},{w},{p}\n" for i, (n, f, w, p) in enumerate(rows)))
