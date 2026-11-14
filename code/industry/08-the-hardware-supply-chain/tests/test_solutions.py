"""Every number in chapter 8's solutions, checked against the exercise scripts' output. All read hand-typed
tables or invented inputs, so all are exact everywhere."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True,
                          timeout=600).stdout


def has(out, *strings):
    for s in strings:
        assert s in out, s


def test_exercises():
    has(run("ex1_quarters.py"), "2025Q2: HHI 4,762", "2025Q3: HHI 4,106", "2025Q4: HHI 4,174", "2026Q1: HHI 4,246",
        "2026Q2: HHI 3,913")
    has(SOL, "4\\,762 in the second quarter of 2025, 4\\,106, 4\\,174 and 4\\,246", "3\\,913 in the second quarter")
    has(run("ex2_others.py"), "HHI 5,171 to 5,235; spread 64; TSMC alone 5,041", "8 firms of 1%: 5,179",
        "HHI 5,428 to 5,477; spread 49; TSMC alone 5,329", "7 firms of 1%: 5,435")
    has(SOL, "between 5\\,171 and 5\\,235, a spread of 64", "between 5\\,428 and 5\\,477, a spread of 49",
        "give 5\\,179 and 5\\,435", "5\\,041 and 5\\,329")
    has(run("ex3_bases.py"), "Samsung   revenue  15%  shipments  17%  ratio 0.88", "ratio 1.03", "ratio 1.00",
        "HHI revenue 4,762, shipments 4,574")
    has(SOL, "a ratio of 0.88; SK~hynix's ratio is 1.03 and Micron's 1.00", "4\\,762 by revenue and 4\\,574")
    has(run("ex4_equivalent.py"), "2026-11: 1.00 to 1.00", "2026Q2: 1.83 to 1.84", "2026Q2: 2.56 to 2.56")
    has(SOL, "1.00 firm", "between 1.83 and 1.84", "HBM to 2.56")
    has(run("ex5_clusters.py"), "PUE 1.09: 14 MW, PUE 1.3: 17 MW", "PUE 1.09: 139 MW, PUE 1.3: 166 MW",
        "PUE 1.09: 1,390 MW, PUE 1.3: 1,658 MW", "+149 TWh = 10.3 clusters", "+404 TWh = 27.8 clusters")
    has(SOL, "14~MW at a PUE of 1.09 and 17~MW", "139 and 166~MW", "1\\,390 and 1\\,658~MW", "between 149 and 404",
        "between 10.3 and 27.8")
    has(run("ex6_tpp.py"), "FP8    3958 with sparsity -> dense  1979.0 x  8 bits = TPP 15,832",
        "BF16   1979 with sparsity -> dense   989.5 x 16 bits = TPP 15,832", "TPP  1,600:   100.0",
        "TPP  2,400:   150.0", "TPP  4,800:   300.0", "TPP 21,000:  1312.5")
    has(SOL, "all give 15\\,832", "100 dense 16-bit tera-operations a second at TPP 1\\,600, 150 at 2\\,400, 300 at"
        " 4\\,800 and 1\\,312.5 at 21\\,000")
    has(run("ex7_design_around.py"), "Alpha    TPP 4,992  density  6.24  link 600  2022 yes  2023 3A090.a",
        "Alpha-L  TPP 4,992  density  6.24  link 400  2022 no   2023 3A090.a",
        "Beta     TPP 2,240  density  2.80  link 900  2022 no   2023 neither",
        "Gamma    TPP 1,920  density  6.40  link 400  2022 no   2023 3A090.a",
        "Delta    TPP 2,560  density  2.13  link 900  2022 no   2023 3A090.b")
    has(SOL, "(TPP 1\\,920, density 6.40)", "Delta (TPP 2\\,560, density 2.13)", "Beta (TPP 2\\,240, density 2.80)")
    has(run("ex8_projections.py"), "LBNL 2023: 176 TWh", "(45% of 415): 187 TWh", "= 425 TWh in 2030",
        "13.4% a year", "13.1% a year carried to 2030: 415 TWh", "26.9% a year carried to 2030: 935 TWh")
    has(SOL, "187~TWh", "425~TWh in 2030", "13.4\\,\\% a year", "13.1\\,\\%, carried to 2030 gives 415~TWh",
        "high rate 935~TWh")


def test_problem():
    out = run("pb_chain.py")
    has(out, "tools     HHI 10,000 (1.00 equal firms)  at risk 10.0%  available 0.9000",
        "wafers    HHI  5,138 (1.95 equal firms)  at risk 14.0%  available 0.8750",
        "memory    HHI  3,878 (2.58 equal firms)  at risk 15.0%  available 0.9000",
        "packaging HHI  7,450 (1.34 equal firms)  at risk 21.2%  available 0.8025",
        "assembly  HHI  3,450 (2.90 equal firms)  at risk 20.0%  available 0.9200",
        "month  0: chain at 0.8025, bound by packaging", "month  9: chain at 0.9000, bound by tools",
        "month 15: chain at 0.9000, bound by tools", "month 18: chain at 1.0000, whole",
        "output lost: 2.678 months", "without the tools disruption: 1.778 months lost (saves 0.900)",
        "without the wafers disruption: 2.678 months lost (saves 0.000)",
        "without the packaging disruption: 1.950 months lost (saves 0.728)",
        "packaging with 30% spare: available 0.8325", "stop binding at month 0: 58.3%")
    has(SOL, "Tools 10\\,000, wafers 5\\,138, memory 3\\,878, packaging 7\\,450, assembly 3\\,450",
        "\\textbf{3.} 1.34.", "packaging 21.2\\,\\%", "Tools 0.9000, wafers 0.8750, memory 0.9000, packaging 0.8025,"
        " assembly 0.9200", "\\textbf{11.} 2.678 months", "1.778 months are lost, a saving of 0.900",
        "falls to 1.950 months, a saving of 0.728", "30\\,\\% spare gives 0.8325", "58.3\\,\\% spare")
