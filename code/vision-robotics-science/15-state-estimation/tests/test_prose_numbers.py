"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("After 60\\,s dead reckoning is 1.65\\,m ahead", "s01_sensors", "after 60 s: true 47.84 m, dead reckoning 49.49 m"),
    ("Its root-mean-square error is 1.079\\,m, the readings' 0.517\\,m, and their average's 0.596\\,m", "s01_sensors",
     "rms error: dead reckoning 1.079 m, readings 0.517 m, their average 0.596 m"),
    ("The grid filter's error is 0.128\\,m, four times smaller than the readings', and its belief has a standard deviation of 0.121\\,m",
     "s02_grid", "grid of 3750 cells: rms error 0.128 m; belief sd after 60 s 0.121 m"),
    ("The Kalman filter's error is 0.128\\,m and its standard deviation 0.121\\,m, with a steady gain of 0.0582. Its means and the grid's differ by at most $5.7 \\times 10^{-14}$\\,m",
     "s03_kalman", "Kalman filter: rms error 0.128 m; sd after 60 s 0.121 m; gain 0.0582 against the grid: means differ by at most 5.7e-14 m"),
    ("the position error is 0.160\\,m and the speed is estimated to 0.163\\,m/s, while the true speed runs from 0.12 to 1.58\\,m/s",
     "s04_constant_velocity", "rms error 0.160 m in position, 0.163 m/s in speed (the true speed runs from 0.12 to 1.58 m/s)"),
    ("With a true wheel the intervals cover 95.4\\,\\%, the mean NIS is 0.994 and 4.9\\,\\% exceed 3.84", "s05_consistency",
     "true wheel: 95 % intervals cover 95.4%; rms error 0.118 m mean NIS 0.994; above 3.84: 4.9%"),
    ("With the worn wheel the coverage falls to 85.4\\,\\%, while the NIS barely moves, 1.046 and 5.4\\,\\%", "s05_consistency",
     "worn wheel: 95 % intervals cover 85.4%; rms error 0.163 m mean NIS 1.046; above 3.84: 5.4%"),
    ("With $q$ a hundred times too small, the error grows to 0.830\\,m and the intervals cover 11.2\\,\\%; the mean NIS is 3.76, and 30.3\\,\\% of the values exceed 3.84",
     "s06_overconfident", "q x 0.01 : rms error 0.830 m; cover 11.2%; mean NIS 3.76, above 3.84: 30.3%"),
    ("With $q$ a hundred times too large, the error is 0.268\\,m and the coverage 98.6\\,\\%", "s06_overconfident",
     "q x 100 : rms error 0.268 m; cover 98.6%"),
    ("trusts a position that is 0.83\\,m off on average", "s06_overconfident", "rms error 0.830 m"),
    ("The fixes are 0.724\\,m off on average, the constant-velocity filter 0.351\\,m, the EKF 0.128\\,m. The linear filter is 0.254\\,m off going straight and 0.390\\,m in turns; the EKF's heading is right to 1.59 degrees",
     "s07_ekf", "position error (rms): fixes 0.724 m, constant velocity 0.351 m, EKF 0.128 m constant velocity: 0.254 m going straight, "
     "0.390 m turning EKF heading error (rms) 1.59 deg"),
    ("Off by 30 degrees, the worst position error is 0.72\\,m and the heading recovers in 4.8\\,s", "s08_bad_heading",
     "off 30 deg: worst error 0.72 m at 2.2 s, the filter's sd then 0.14 m heading within 5 deg for good after 4.8 s"),
    ("Off by 90, 2.48\\,m and 16.9\\,s; off by 150, 5.69\\,m at 6.4\\,s, and 29.3\\,s before the heading is right. Every time, the filter's standard deviation says 0.14\\,m",
     "s08_bad_heading", "off 90 deg: worst error 2.48 m at 3.5 s, the filter's sd then 0.14 m heading within 5 deg for good after 16.9 s "
     "off 150 deg: worst error 5.69 m at 6.4 s, the filter's sd then 0.14 m heading within 5 deg for good after 29.3 s"),
    ("its position is up to 5.69\\,m off while it claims 0.14", "s08_bad_heading", "worst error 5.69 m at 6.4 s, the filter's sd then 0.14 m"),
    ("The robot ends at 2.00\\,m and the EKF says 15.31\\,m. With 100 particles the true side has no weight left at 5\\,s and the filter ends at 8.64\\,m",
     "s09_particles", "truth at 15 s: 2.00 m; the EKF says 15.31 m 100 particles: true side's weight 0.00 at 5 s, 0.00 at 6 s; at 15 s 8.64 m"),
    ("With 1\\,000 and 10\\,000 the true side holds 0.21 and 0.38 of the weight at 5\\,s, all of it at 6\\,s, and the filter ends at 2.02\\,m",
     "s09_particles", "1000 particles: true side's weight 0.21 at 5 s, 1.00 at 6 s; at 15 s 2.02 m 10000 particles: true side's weight "
     "0.38 at 5 s, 1.00 at 6 s; at 15 s 2.02 m"),
    ("Without resampling the effective sample size falls from 68.6 after the first reading to 8.2 at 5\\,s and 1.9 at 15\\,s, and the intervals cover 69.8\\,\\%",
     "s10_resampling", "resampling off: median effective sample size 68.6 at 0.1 s, 8.2 at 5 s, 1.9 at 15 s rms error 0.050 m; 95 % intervals cover 69.8%"),
    ("With it, the size stays near 980, and the intervals cover 96.5\\,\\%", "s10_resampling",
     "resampling on : median effective sample size 68.6 at 0.1 s, 977.4 at 5 s, 988.8 at 15 s rms error 0.034 m; 95 % intervals cover 96.5%"),
    ("the error is still small, 0.050\\,m against 0.034", "s10_resampling", "rms error 0.034 m"),
    ("With all three the error is 0.232\\,m. Without odometry it is 0.606\\,m; without the gyro 1.879\\,m; without fixes 0.796\\,m, with 3.942\\,m in the worst drive at 60\\,s; fixes alone, 1.887\\,m",
     "s11_fusion", "all three: rms error 0.232 m; at 60 s, worst of 10 0.357 m no odometry: rms error 0.606 m; at 60 s, worst of 10 0.987 m "
     "no gyro: rms error 1.879 m; at 60 s, worst of 10 3.593 m no fixes: rms error 0.796 m; at 60 s, worst of 10 3.942 m "
     "fixes only: rms error 1.887 m"),
    ("On the 20 turning clips, no motion model gives 10 identity switches, chapter~4's velocity 12, and the Kalman filter 4",
     "s12_kalman_tracker", "no motion: 10 velocity (ch. 4): 12 Kalman: 4"),
]


def output(step):
    return " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data():
    drive = table("drive.csv")
    kal = [abs(float(r["kalman"])) for r in drive]
    band = [float(r["band"]) for r in drive]
    assert round(max(kal), 2) == 0.37 and round(band[0], 2) == 0.20 and round(band[-1], 2) == 0.24
    assert round(sum(k <= b for k, b in zip(kal, band, strict=True)) / len(drive), 3) == 0.918
    assert round(float(drive[-1]["dead"]), 2) == 1.65
    assert "stays within 0.37\\,m" in TEX and "91.8\\,\\% of the time" in TEX and "from $\\pm 0.20$\\,m" in TEX
    cover = {round(float(r["scale"]), 2): r for r in table("coverage.csv")}
    assert float(cover[3.16]["cover"]) == 0.9683 and float(cover[3.16]["nis"]) == 0.975
    assert float(cover[0.01]["cover"]) == 0.1115 and float(cover[1.0]["cover"]) == 0.8538
    best = min(cover.values(), key=lambda r: abs(float(r["cover"]) - 0.95))
    assert best["scale"] == "3.162"
    assert "the coverage, 96.8\\,\\%, is closest to 95\\,\\% and the NIS is 0.975" in TEX
    parts = table("particles.csv")
    at = lambda t: {float(r["x"]): float(r["weight"]) for r in parts if r["t"] == t}  # noqa: E731
    first, wait, moved, end = at("0.1"), at("5.0"), at("6.0"), at("15.0")
    assert sum(w for x, w in first.items() if x < 10) > 0.3 and sum(w for x, w in first.items() if x > 10) > 0.3
    assert sum(w for x, w in wait.items() if x > 10) > sum(w for x, w in wait.items() if x < 10)
    assert sum(w for x, w in moved.items() if 6.2 < x < 6.8) > 0.99 and sum(w for x, w in end.items() if 1.7 < x < 2.3) > 0.99


def test_derived_numbers():
    assert round(49.49 - 47.84, 2) == 1.65 and round(0.517 / 0.128) == 4
    assert round(math.sqrt((1.079**2 + 0.517**2) / 4), 3) == 0.598
    gain = 0.25 / (0.25 + 0.16)
    assert round(gain, 2) == 0.61 and round(1 + gain * 0.6, 2) == 1.37 and round(math.sqrt((1 - gain) * 0.25), 2) == 0.31
    assert round(1.96 * 0.121, 2) == 0.24 and round(0.830 / 0.163) == 5 and round(1 / 0.112) == 9 and round(1 / (1 - 0.854)) == 7
    assert round(15.31 - 2.00) == 13
    for text in ("$(1.079^2 + 0.517^2)/4 = 0.598^2$", "$0.25 / (0.25 + 0.16) = 0.61$", "moves to 1.37\\,m",
                 "shrinks to 0.31\\,m", "one time in seven", "one time in nine", "the error is five times larger",
                 "ends 13\\,m off", "by 6\\,\\% of its surprise", "an error four times smaller than the sensor's"):
        assert text in TEX, text
