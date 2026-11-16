"""The chapter's estimators, from steps/promo.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import promo  # noqa: E402

ESTIMATORS, START, load, prepare = promo.ESTIMATORS, promo.START, promo.load, promo.prepare
adjusted, bootstrap = promo.adjusted, promo.bootstrap
naive_change, trend_change = promo.naive_change, promo.trend_change
