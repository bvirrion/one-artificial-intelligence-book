"""Every number in chapter 15's solutions, checked against the exercise scripts' output. All read
the hand-typed table or fixed inputs, so all are exact everywhere."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES,
                          check=True, timeout=600).stdout


def has(out, *strings):
    for s in strings:
        assert s in out, s


def test_exercises():
    has(run("ex1_changes.py"), "stood   29 days", "stood  501 days", "stood  341 days", "stood   79 days")
    has(SOL, "it stood 29 days", "501 days from the decision", "pause stood 341 days", "\\emph{Bouck} 79")
    has(run("ex2_moffatt.py"), "$  979.48", "$  650.88  (39.9% of the price paid)",
        "$  812.02  (damages 80.2% of it)")
    has(SOL, "\\$979.48", "\\$650.88, 39.9\\,\\%", "80.2\\,\\% of it")
    has(run("ex3_ceilings.py"), "75.0% of 83(5)", "18.8% of 83(5)", "1.9% of 83(5)", "EUR 500M in 83(4)")
    has(SOL, "75.0\\,\\%", "18.8\\,\\% at EUR~2bn", "1.9\\,\\% at EUR~20bn", "turnover of EUR~500M")
    has(run("ex4_scrub.py"), "replaced 4 strings; 3 of 3 names left")
    has(SOL, "It replaces 4 strings", "leaves all 3 names")
    has(run("ex5_insignificant.py"), "0 extractions in  10,000 prompts: rate below 3.00e-04",
        "3 extractions in  10,000 prompts: rate below 7.75e-04", "below 1e-05 with no extraction: 299,572",
        "below 1e-07 with no extraction: 29,957,322")
    has(SOL, "$3.00\\times10^{-4}$", "$7.75\\times10^{-4}$", "299,572 prompts", "29,957,322")
    has(run("ex6_open.py"), "652 days", "792 days", "581 days", "269 days", "542 days",
        "median age 581 days, oldest 792 days")
    has(SOL, "652 days", "792 days (Google), 581 and 269 days (X)", "542 days", "median is 581 days")
    has(run("ex7_cadence.py"), "$5.576M", "$  139,400", "$   46,467", "$   23,233", "$   11,617",
        "monthly cadence: 558")
    has(SOL, "\\$139,400, \\$46,467, \\$23,233 and \\$11,617", "558 requests a month")
    has(run("ex8_membership.py"), "0.01: membership AUC 0.993", "0.1: membership AUC 0.989",
        "1.0: membership AUC 0.907", "10.0: membership AUC 0.730")
    has(SOL, "0.993 with smoothing 0.01, 0.989 with 0.1, 0.907 with 1 and 0.730 with 10")


def test_problem():
    out = run("pb_erasure.py")
    has(out, "2,788,000 GPU-hours at $2.00 = $5.576M", "A output filter                     550",
        "B scrub for next model              150", "C retrain monthly               139,550",
        "D unlearning monthly                847", "C $69,850, D $498.5")
    has(SOL, "\\$139,550, with the \\$150", "\\textbf{13.} \\$847.", "\\$550 for the filter",
        "\\$69,850 per erasure", "\\$498.5", "\\$550 for an output filter, \\$150 for scrubbing")
