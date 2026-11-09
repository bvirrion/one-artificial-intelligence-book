"""Exercise 8: what the standard board, 7 columns and 6 rows, would cost our solver and our loop, from this board's
measured numbers and the position counts of Tromp's table."""
import re
import resource
import time
from pathlib import Path

from lab.rl_games import ConnectK, solve, table_size

ours, standard = 3_945_711, 4_531_985_219_092  # positions, 5 x 4 and 7 x 6 (Tromp's table)
start = time.process_time()
solve(ConnectK(4, 5, 4, gravity=True))
seconds = time.process_time() - start
megabytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
stored = table_size(ConnectK(4, 5, 4, gravity=True))
print(f"our solver on 5 x 4: {stored:,} positions stored, {seconds:.0f} s, peak memory {megabytes:,.0f} MB "
      f"({megabytes * 1e6 / stored:.0f} bytes a stored position, the process included)")
ratio = standard / ours
print(f"7 x 6 has {ratio:,.0f} times the positions of 5 x 4")
print(f"our solver, scaled: {megabytes * ratio / 1e6:,.0f} TB of memory and {seconds * ratio / 86400:,.0f} days on one "
      "core, if both grew only in proportion")
s04 = (Path(__file__).resolve().parents[1] / "outputs" / "s04_search.txt").read_text()
rate = float(re.search(r"random net\s*:\s*([\d,]+) simulations", s04).group(1).replace(",", ""))
moves = 1119 / 60  # s05: positions per game on 5 x 4
for cols, rows in ((5, 4), (7, 6)):
    plies = rows * cols * moves / 20  # games filling the same share of the board
    print(f"{cols} x {rows}: about {plies:.0f} moves a game; 60 games x 50 simulations: "
          f"{60 * plies * 50 / rate:.0f} s of self-play an iteration at our speed, with our small net")
