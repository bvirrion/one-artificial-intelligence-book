import math
from dataclasses import dataclass

from lab.runplan import plan


@dataclass(frozen=True)
class Shape:  # an invented run: a shape of 6.5 billion parameters by our counting rules, on a trillion tokens
    d: int = 4096
    heads: int = 32
    blocks: int = 32
    block_size: int = 4096
    batch: int = 1024


MACHINES, MTBF, SAVE, RESTART = 2048, 50_000.0, 60.0, 600.0  # machine hours between failures; seconds
TOKENS, DAYS = 1e12, 30  # thirty days of updates, with no failure
rate = TOKENS / (DAYS * 86400)
M = MTBF / MACHINES * 3600  # seconds between failures of the whole job: one machine stops it
young = math.sqrt(2 * SAVE * M)
print(f"the job fails every {M / 3600:.1f} hours: {DAYS * 86400 / M:.1f} failures in {DAYS} days of updates")
print(f"Young's interval sqrt(2 C M) = {young:,.0f} s, {young / 60:.0f} minutes")
print(f"{'save every':>12s}{'saving h':>10s}{'failures h':>12s}{'overhead':>10s}")
for minutes in (10, 30, young / 60, 180, 720):
    sheet = plan(Shape(), TOKENS, rate, machines=MACHINES, mtbf_hours=MTBF, ckpt_seconds=SAVE,
                 restart_seconds=RESTART, interval=60 * minutes)
    lines = sheet.lines
    print(f"{minutes:9.0f} min{lines['checkpoints'] / 3600:10.1f}{lines['failures'] / 3600:12.1f}"
          f"{sheet.seconds / lines['updates'] - 1:10.2%}")
