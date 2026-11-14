"""Every number in chapter 7's solutions, checked against the exercise scripts' output. All read hand-typed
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
    has(run("ex1_total.py"), "Microsoft  three years $ 137.1B", "Alphabet   three years $ 176.2B",
        "Amazon     three years $ 267.5B", "Meta       three years $ 134.0B", "four firms $714.9B; last year 2.55")
    has(SOL, "Microsoft spent \\$137.1B, Alphabet \\$176.2B, Amazon \\$267.5B and Meta \\$134.0B: \\$714.9B",
        "2.55 times")
    has(run("ex2_effects.py"), "sum of stated first-year effects on profit: +9.14B")
    has(SOL, "about \\$9.1B")
    has(run("ex3_writeoff.py"), "written life 5: left at retirement after 3, 4, 5 years: $180M, $90M, $0M",
        "written life 6: left at retirement after 3, 4, 5 years: $225M, $150M, $75M")
    has(SOL, "\\$90M on the books at a five-year life and \\$150M at six; after three years, \\$180M and \\$225M")
    has(run("ex4_tornado.py"), "purchase_per_gpu         x0.5 $1.16  x1.5 $2.45  swing $1.29", "swing $0.27",
        "facility_per_kw_month    x0.5 $1.68  x1.5 $1.94  swing $0.26", "swing $0.16", "swing $0.10")
    has(SOL, "from \\$1.16 to \\$2.45", "\\$1.29", "\\$0.27", "\\$0.26", "\\$0.16", "\\$0.10")
    has(run("ex5_power.py"), "power $0.160, total $1.81, power 8.8%", "total $1.78, power 7.5%",
        "total $1.89, power 12.7%")
    has(SOL, "\\$0.160 of \\$1.81, 8.8\\,\\%", "\\$1.78 (7.5\\,\\%)", "\\$1.89 (12.7\\,\\%)")
    has(run("ex6_rented_idle.py"), "useful 90%: own 5 yr breaks even at 29%, own 6 yr breaks even at 27%",
        "useful 70%: own 5 yr breaks even at 23%, own 6 yr breaks even at 21%")
    has(SOL, "at 29\\,\\% (five years) and 27\\,\\% (six); at 70\\,\\%, at 23\\,\\% and 21\\,\\%")
    has(run("ex7_falling_rent.py"), "breaks even at 33%", "mean $4.11", "breaks even at 44%", "mean $3.07",
        "breaks even at 59%")
    has(SOL, "\\$4.11 and owning breaks even at 44\\,\\%", "\\$3.07 and the break-even 59\\,\\%")
    has(run("ex8_backlog.py"), "ratio 5.81", "ratio 2.66", "ratio 1.85", "CoreWeave  RPO $60.7B, capex not in")
    has(SOL, "5.81 times", "2.66 times", "1.85 times")


def test_problem():
    has(run("pb_rent_own.py"), "$35,000: 5 yr $1.52, 6 yr $1.39", "$45,000: 5 yr $1.81, 6 yr $1.63",
        "$55,000: 5 yr $2.09, 6 yr $1.88", "capital, 71% of $1.81", "mean utilisation 0.733",
        "own 5 yr: $2.46", "own 6 yr: $2.23", "own 5 yr by year: $3.61, $2.26, $2.01",
        "own 5 yr $97M; rent $219M", "own 5 yr: 32.6%", "own 6 yr: 29.5%", "price at the profile: $123,938",
        "idle after year 3: $2.66 a GPU-hour; break-even 48.1%", "$2.04 a GPU-hour; break-even 36.8%")
    has(SOL, "From \\$1.52 to \\$2.09 at five years, and from \\$1.39 to \\$1.88", "\\textbf{5.} 0.733.",
        "\\textbf{9.} \\$3.61, \\$2.26 and \\$2.01.", "Owning \\$97M, renting \\$219M", "\\textbf{11.} 32.6",
        "\\textbf{12.} 29.5", "About \\$124\\,000", "break-even at 48.1", "break-even at 36.8")
    has(run("../steps/s08_breakeven.py"), "own 5 yr at 33%", "own 6 yr at 29%")
    has(SOL, "useful work 33\\,\\% of the time; 29\\,\\% at a six-year life", "costs \\$9.04, at 100\\,\\% \\$1.81")
