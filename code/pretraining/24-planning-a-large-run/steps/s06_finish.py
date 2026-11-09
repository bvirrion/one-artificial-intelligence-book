import math
from dataclasses import dataclass

import numpy as np
from lab.runplan import finish_time, plan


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


def sheet(**change):
    given = {"machines": MACHINES, "mtbf_hours": MTBF, "ckpt_seconds": SAVE, "restart_seconds": RESTART,
             "interval": young, **change}
    return plan(Shape(), TOKENS, TOKENS / given.pop("days", DAYS) / 86400, **given)


base = sheet()
days = finish_time(base) / 86400
print(f"planned {base.seconds / 86400:.2f} days; drawn: mean {days.mean():.2f}, P50 {np.median(days):.2f}, "
      f"P90 {np.quantile(days, 0.9):.2f}; later than the plan: {(days > base.seconds / 86400).mean():.0%}")
print(f"{'what moves':34s}{'mean':>7s}{'P90':>7s}{'late':>6s}")
for name, change in (("machines fail twice as often", {"mtbf_hours": MTBF / 2}),
                     ("a restart takes 30 minutes", {"restart_seconds": 1800.0}),
                     ("a save takes 5 minutes", {"ckpt_seconds": 300.0}),
                     ("the rate is known to 3 %", {"rate_sd": 0.03}),
                     ("the rate is 5 % below the plan", {"days": DAYS / 0.95})):
    drawn = finish_time(sheet(**change)) / 86400
    print(f"{name:34s}{drawn.mean():7.2f}{np.quantile(drawn, 0.9):7.2f}{(drawn > base.seconds / 86400).mean():6.0%}")
