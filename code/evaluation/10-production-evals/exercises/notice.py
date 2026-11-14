"""Exercise 4: the retry rate's verdict on B against A as users notice wrong plurals more often:
the plural rate of NOTICE from 0.4 to 0.9, the other families unchanged."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import traffic  # noqa: E402
from lab.evalstats import paired_diff  # noqa: E402
from signals import outcomes  # noqa: E402

convs = traffic.week()
for rate in (0.4, 0.6, 0.9):
    traffic.NOTICE["plural"] = rate
    retry = {v: [float(a == "retry") for _, a in outcomes(v, convs)] for v in ("A", "B")}
    d = paired_diff(retry["B"], retry["A"])
    print(f"plural noticed {rate}: B - A retried {d.interval.fmt()}  p {d.p:.2g}")
