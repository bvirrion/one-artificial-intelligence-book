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
    ("With $k = 1\\,000$\\,N/m the ball sinks 15.0\\,cm, with $10\\,000$ 4.5\\,cm, with $100\\,000$ 1.4\\,cm, as the energy balance says, and it bounces back to 1.000, 1.001 and 1.004\\,m",
     "s01_drop", "k = 1,000 N/m: sinks 15.0 cm (energy balance 15.0); bounces back to 1.000 m k = 10,000 N/m: sinks 4.5 cm (energy balance 4.5); "
     "bounces back to 1.001 m k = 100,000 N/m: sinks 1.4 cm (energy balance 1.4); bounces back to 1.004 m"),
    ("bounces back to 1.00\\,m, as it should with nothing to dissipate its energy. Make the spring three times stiffer", "s02_stiffness", "k = 1,000,000 N/m: stable below 2.00 ms; highest after the drop 1.00 m"),
    ("and it bounces to 3.72\\,m; a hundred times stiffer, and it bounces to 651\\,m", "s02_stiffness", "651.37 m"),
    ("Up to $10^6$\\,N/m the ball bounces back to 1.00\\,m. At $3 \\times 10^6$, whose stable step is 1.15\\,ms, it bounces to 3.72\\,m; at $4 \\times 10^6$, 8.44\\,m; at $10^7$, 48.37\\,m; at $10^8$, 651.37\\,m",
     "s02_stiffness", "k = 3,000,000 N/m: stable below 1.15 ms; highest after the drop 3.72 m k = 4,000,000 N/m: stable below 1.00 ms; highest after the drop 8.44 m "
     "k = 10,000,000 N/m: stable below 0.63 ms; highest after the drop 48.37 m k = 100,000,000 N/m: stable below 0.20 ms; highest after the drop 651.37 m"),
    ("With no damper the restitution is 1.000. With dampers of 10, 40 and 100\\,N\\,s/m (damping ratios 0.05, 0.20 and 0.50) it is 0.859, 0.566 and 0.276, against 0.854, 0.527 and 0.163",
     "s03_damping", "c = 10.0 N s/m (damping ratio 0.05): restitution 0.859; a damped spring's half-cycle 0.854 c = 40.0 N s/m (damping ratio 0.20): restitution 0.566; "
     "a damped spring's half-cycle 0.527 c = 100.0 N s/m (damping ratio 0.50): restitution 0.276; a damped spring's half-cycle 0.163"),
    ("Pushed at 0.5, 1 and 2\\,m/s, the block slides 4.2, 16.9 and 67.9\\,cm, against 4.2, 17.0 and 68.0 from Coulomb's law",
     "s04_friction", "pushed at 0.5 m/s: slides 4.2 cm; Coulomb's law gives 4.2 cm pushed at 1.0 m/s: slides 16.9 cm; Coulomb's law gives 17.0 cm "
     "pushed at 2.0 m/s: slides 67.9 cm; Coulomb's law gives 68.0 cm"),
    ("With $\\varepsilon = 0.1$, 0.01 and 0.001\\,m/s the block creeps 404.24, 40.45 and 4.05\\,cm in 60\\,s, at the speeds 67.423, 6.742 and 0.674\\,mm/s",
     "s05_creep", "eps 0.1: after 60 s the block has crept 404.24 cm down; the balance speed 67.423 mm/s eps 0.01: after 60 s the block has crept 40.45 cm down; "
     "the balance speed 6.742 mm/s eps 0.001: after 60 s the block has crept 4.05 cm down; the balance speed 0.674 mm/s"),
    ("creeps 40\\,cm down it in a minute", "s05_creep", "40.45 cm"),
    ("On 10 degrees the block moves 0.00\\,cm in 60\\,s. On 20 degrees, where $\\tan 20^\\circ = 0.36$ exceeds $\\mu$, it slides 29.51\\,cm in 1\\,s against 29.49 from Coulomb's law. Pushed on the table at 1\\,m/s, it slides 16.9\\,cm",
     "s06_impulse", "10 deg slope: after 60 s the block is 0.00 cm down 20 deg slope: after 1 s the block is 29.51 cm down Coulomb's law on 20 deg: 29.49 cm in 1 s; "
     "pushed at 1 m/s on the table, 16.9 cm"),
    ("At 0.1, 1 and 10\\,ms both give 17.0, 16.9 and 16.5\\,cm. At 30\\,ms the smoothed law gives 12.9\\,cm and the impulses 15.5",
     "s07_compare", "step 0.1 ms: smoothed friction 17.0 cm, impulses 17.0 cm step 1.0 ms: smoothed friction 16.9 cm, impulses 16.9 cm "
     "step 10.0 ms: smoothed friction 16.5 cm, impulses 16.5 cm step 30.0 ms: smoothed friction 12.9 cm, impulses 15.5 cm"),
    ("With $\\mu = 0.3$ the block ends at 1.058\\,m with impulses at 1\\,ms, 1.060 at 5\\,ms, and 1.058 and 1.061 with the smoothed law. With $\\mu = 0.2$ it ends at 1.086\\,m, with 0.4 at 1.044",
     "s08_arm_push", "impulse, 1 ms steps, mu 0.3: block ends at 1.058 m impulse, 5 ms steps, mu 0.3: block ends at 1.060 m penalty, 1 ms steps, mu 0.3: block ends at 1.058 m "
     "penalty, 5 ms steps, mu 0.3: block ends at 1.061 m impulse, 1 ms steps, mu 0.2: block ends at 1.086 m impulse, 1 ms steps, mu 0.4: block ends at 1.044 m"),
    ("At 1\\,ms the bounces reach 0.55, 0.30, 0.15 and 0.08\\,m; at 10\\,ms, 0.51, 0.27, 0.19 and 0.09; at 15\\,ms, 0.38, 0.33, 0.08 and 0.02; at 19\\,ms, 4.06, 25.37, 1.10 and 9.90\\,m",
     "s09_energy", "step 1.0 ms: bounce heights 0.55, 0.30, 0.15, 0.08 m step 10.0 ms: bounce heights 0.51, 0.27, 0.19, 0.09 m "
     "step 15.0 ms: bounce heights 0.38, 0.33, 0.08, 0.02 m step 19.0 ms: bounce heights 4.06, 25.37, 1.10, 9.90 m"),
    ("climbs to 25\\,m", "s09_energy", "25.37"),
    ("At 5 and 15\\,m/s no ball gets through. At 21\\,m/s 5\\,\\% do, at 30\\,m/s 33\\,\\%, at 40\\,m/s 50\\,\\%, at 100\\,m/s 80\\,\\%. With the swept test, none",
     "s10_tunnel", "5 m/s ( 5 mm a step): 0% pass through; swept test: 0% 15 m/s ( 15 mm a step): 0% pass through; swept test: 0% "
     "21 m/s ( 21 mm a step): 5% pass through; swept test: 0% 30 m/s ( 30 mm a step): 33% pass through; swept test: 0% "
     "40 m/s ( 40 mm a step): 50% pass through; swept test: 0% 100 m/s (100 mm a step): 80% pass through; swept test: 0%"),
    ("stops a ball thrown at 15\\,m/s and lets through half the balls thrown at 40\\,m/s", "s10_tunnel", "40 m/s ( 40 mm a step): 50% pass through"),
    ("In the simulator the block ends 0.6\\,mm short and is within 2\\,mm after 0.79\\,s. With friction 0.36 it ends 6.5\\,mm short; with a 20\\,ms delay it overshoots by 13.0\\,mm and ends 4.5\\,mm past; with both, 5.0\\,mm short. In none of the three is it within 2\\,mm at 6\\,s",
     "s11_sim_gap", "the simulator: ends -0.6 mm off, overshoot 0.0 mm, within 2 mm after 0.79 s friction 0.36: ends -6.5 mm off, overshoot 0.0 mm, still outside 2 mm at 6 s "
     "delay 20 ms : ends +4.5 mm off, overshoot 13.0 mm, still outside 2 mm at 6 s both : ends -5.0 mm off, overshoot 0.0 mm, still outside 2 mm at 6 s"),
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
    slide = {round(float(r["dt_ms"]), 1): r for r in table("slide.csv")}
    assert float(slide[25.1]["smoothed"]) == 16.128 and float(slide[50.0]["smoothed"]) == 24.924
    assert float(slide[50.0]["impulse"]) == 14.549
    assert all(abs(float(r["smoothed"]) - float(r["impulse"])) < 0.01 for d, r in slide.items() if d < 10)
    assert all(float(r["impulse"]) < 16.99 for r in slide.values())
    for text in ("16.13\\,cm at 25\\,ms, 24.92 at 50", "to 14.55\\,cm at 50\\,ms", "agree within 0.01\\,cm"):
        assert text in TEX, text
    energy = table("energy.csv")
    by = {d: [(float(r["t"]), float(r["ratio"])) for r in energy if r["dt_ms"] == d] for d in ("1", "15", "19")}
    assert round(by["1"][-1][0], 1) == 3.0 and round(by["15"][-1][0], 1) == 2.3
    assert round(max(e for _, e in by["19"]), 1) == 25.6 and round(by["19"][-1][1], 1) == 9.8 and by["19"][-1][0] > 9.9
    assert max(e for _, e in by["1"]) <= 1 and max(e for _, e in by["15"]) <= 1
    for text in ("at rest after 3.0\\,s", "at rest after 2.3\\,s", "$m g^2 h^2 / 2$ per step", "rises to 25.6 times its start and is still 9.8 times at 10\\,s"):
        assert text in TEX, text
    assert (FIG / "scene.png").exists()


def test_derived_numbers():
    assert round(math.pi * math.sqrt(1 / 3e6) * 1000, 2) == 1.81 and round(math.pi * math.sqrt(1 / 1e4) * 1000) == 31
    assert round(2 * 0.01 / (0.3 * 9.81) * 1000, 1) == 6.8 and round(2 * 0.001 / (0.3 * 9.81) * 1000, 2) == 0.68
    assert round((-40 + math.sqrt(1600 + 160000)) / 2e4 * 1000, 1) == 18.1
    assert round(math.degrees(math.atan(0.3)), 1) == 16.7 and round(math.tan(math.radians(10)), 2) == 0.18
    assert round(math.tan(math.radians(20)), 2) == 0.36 and round(9.81 / 1e5 * 1000, 1) == 0.1
    assert round((1.058 - 1.0) * 100, 1) == 5.8 and round((1.061 - 1.058) * 100, 1) == 0.3 and round((1.086 - 1.058) * 100, 1) == 2.8
    assert round(1 / (2 * 0.3 * 9.81) * 100, 2) == 16.99 and round(0.36 / 0.3, 2) == 1.2
    for text in ("$\\pi\\sqrt{m/k} = 1.81$\\,ms", "$\\pi\\sqrt{m/k} = 31$\\,ms", "6.8\\,ms for $\\varepsilon = 0.01$ and 0.68\\,ms for 0.001",
                 "is 18.1\\,ms, not 20", "$\\mu = 0.3$, 16.7 degrees", "$\\tan 10^\\circ = 0.18$", "The block travels 5.8\\,cm",
                 "by at most 0.3\\,cm", "moves it by 2.8\\,cm", "Friction 20\\,\\% higher", "a tenth of a millimetre"):
        assert text in TEX, text
