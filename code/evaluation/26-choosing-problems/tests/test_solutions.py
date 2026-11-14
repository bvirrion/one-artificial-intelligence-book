"""Every numerical answer in the solutions file, recomputed; the scripts run in seconds."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/26-choosing-problems.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    assert (round(0.1 * 0.9 + 0.9 * 0.2, 2), round(0.09 / 0.27, 3)) == (0.27, 0.333)
    assert round(0.01 / 0.73, 4) == 0.0137
    assert (round(30 * 0.9 * 0.7, 1), round(30 * 0.9 * 0.2, 1)) == (18.9, 5.4)
    assert (0.1 * 250, 250 // 5, 25 * 0.27, 50 * 0.27) == (25, 50, 6.75, 13.5)
    assert round(0.9 * 30 / (1 + 0.27 * 30), 2) == 2.97 and round(250 * 0.1 / 31, 2) == 0.81
    for text in ("$0.09/0.27 = 1/3$", "$30 \\times 0.9 \\times 0.7 = 18.9$", "6.75 or 13.5"):
        assert text in SOL, text


def test_scripts():
    out = run("prior_test.py")
    assert "0.02 1.37 2.05 3.26 6.03" in out and "0.60 1.08 1.22 1.35 1.47" in out
    out = run("milestones.py")
    for text in ("milestone at 0.1 (accuracy 0.64): 1.17", "milestone at 0.8 (accuracy 0.88): 0.88",
                 "no milestone: 0.84"):
        assert text in out, text
    out = run("noisy_prior.py")
    for text in ("run every idea: 0.83", "noise 0.0: 1.53 results a year, started ideas good 0.202",
                 "noise 4.0: 0.95"):
        assert text in out, text
    out = run("too_soon.py")
    assert "sensitivity 0.6: kill 1.01" in out and "by formula: 0.486" in out
    out = run("portfolio_mix.py")
    assert "50%: value a year 3.01, two-year windows with nothing 4.8%" in out
    assert "100%: value a year 3.63" in out
    out = run("weekend.py")
    for text in ("break-even 18.9 days (simulated 18.8)", "s 0.9, t 0.5: break-even 10.8 days "
                 "(simulated 10.7); a one-day test is worth a prior 1.57 times"):
        assert text in out, text
    for text in ("0.486", "1.17 results a year", "3.01 value a year", "1.57 against 1.87"):
        assert text in SOL, text
