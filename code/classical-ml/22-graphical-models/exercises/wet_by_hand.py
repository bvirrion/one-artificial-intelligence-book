"""Exercise 1: P(rain | wet) from the four tables, summing out the sprinkler (the neighbour sums to 1)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s02_enumerate import P_RAIN, P_SPRINKLER, P_WET, prob  # noqa: E402


def main():
    wet_and_rain = P_RAIN * (P_SPRINKLER * P_WET[1, 1] + (1 - P_SPRINKLER) * P_WET[1, 0])
    wet_no_rain = (1 - P_RAIN) * (P_SPRINKLER * P_WET[0, 1] + (1 - P_SPRINKLER) * P_WET[0, 0])
    by_hand = wet_and_rain / (wet_and_rain + wet_no_rain)
    return round(wet_and_rain, 4), round(wet_no_rain, 4), round(by_hand, 4), round(prob({"rain": 1}, {"wet": 1}), 4)


if __name__ == "__main__":
    print(main())
