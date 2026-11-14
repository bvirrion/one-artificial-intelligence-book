"""Every numerical answer in the solutions file, recomputed. The arithmetic is fast; the scripts need Fashion-MNIST
in .data-cache and the cached networks, so they are `reference` (restarts.py takes about seven minutes on one core)."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/08-adversarial-examples.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return out.stdout


def test_the_arithmetic_in_the_solutions():
    assert round(5.96 / 8, 3) == 0.745 and "$5.96/255 = 8 \\times 0.745$" in SOL
    assert round(1 - 0.739 - 0.247, 3) == 0.014 and "The remaining 0.014" in SOL
    assert round(0.863 - 0.518, 3) == 0.345 and "largest at 256 levels, 0.345" in SOL
    assert round(0.646 - 0.518, 2) == 0.13 and round(0.668 - 0.518, 2) == 0.15
    assert round(0.863 - 0.770, 2) == 0.09 and "costs nine points of clean accuracy" in SOL
    assert round(0.81 - 0.46, 2) == 0.35 and "a class that lost 35 points" in SOL
    assert 354 // 50 == 7 and 2866 // 50 == 57 and 7218 // 50 == 144
    assert round(0.771 - 0.767, 3) == 0.004 and "four images in a thousand below PGD-10" in SOL


def test_the_weekend_arithmetic():
    assert round(4.30 / 148.3, 3) == 0.029 and round(4.30 / 148.3 * 255, 1) == 7.4
    assert "$\\varepsilon \\approx 4.30/148.3 = 0.029$, about 7.4 grey levels" in SOL
    assert round(82 / 200, 2) == 0.41 and round(284 / 863, 2) == 0.33
    assert round(784 / 64, 2) == 12.25 and round(104.41 / 11.00, 1) == 9.5
    assert 200 - 112 == 88 and "88 of the 200 here" in SOL


SCRIPTS = {
    "clipped.py": ["pixels moved by the full 8/255: 0.739; not moved: 0.247; black in the image: 0.498",
                   "mean change 5.96/255 = 8 x 0.745"],
    "step_size.py": ["step  0.5 x eps/10: with random start 0.716, without 0.725",
                     "step  1.0 x eps/10: with random start 0.594, without 0.537",
                     "step  2.5 x eps/10: with random start 0.526, without 0.522",
                     "step  5.0 x eps/10: with random start 0.532, without 0.531",
                     "step 10.0 x eps/10: with random start 0.551, without 0.556"],
    "transfer_adv.py": ["FGSM   made on the standard copy: target 0.823",
                        "PGD-10 made on the standard copy: target 0.822",
                        "PGD-10 made on the target itself: 0.771"],
    "levels.py": ["  2 levels: clean 0.770, FGSM 0.770, PGD-40 through 0.668",
                  "  4 levels: clean 0.859, FGSM 0.859, PGD-40 through 0.648",
                  " 16 levels: clean 0.866, FGSM 0.866, PGD-40 through 0.637",
                  "256 levels: clean 0.863, FGSM 0.863, PGD-40 through 0.518"],
    "classes.py": ["standard: T-shirt 0.12/0.69, trouser 0.94/0.98, pullover 0.32/0.85, dress 0.59/0.88, "
                   "coat 0.19/0.67",
                   "pgd: T-shirt 0.80/0.88, trouser 0.98/0.98, pullover 0.70/0.84, dress 0.82/0.89, coat 0.63/0.83",
                   "sandal 0.89/0.93, shirt 0.19/0.46, sneaker 0.84/0.96"],
    "queries.py": ["k = 1: gradient still caught 14/50 after 354 queries; random, 7 per request: 19/50",
                   "k = 4: gradient still caught 5/50 after 2866 queries; random, 57 per request: 8/50",
                   "k = 8: gradient still caught 3/50 after 7218 queries; random, 144 per request: 6/50"],
    "bow.py": ["most negative: [('size', -6.1), ('length', -6.1), ('colour', -6.0), ('time', -4.84)]",
               "clean: caught 15/50", "k = 1: caught 0/50", "k = 8: caught 0/50"],
    "weekend.py": ["margin: median 4.30; ||g||_1: median 148.3 over 784 pixels",
                   "eps 1/255: predicted flips   8, actual   7 of 200; actual drop / eps||g||_1, median 0.91",
                   "eps 8/255: predicted flips 112, actual  82 of 200; actual drop / eps||g||_1, median 0.82",
                   "digits  n =  64: mean |g_i| 0.1718, mean ||g||_1 11.00",
                   "fashion n = 784: mean |g_i| 0.1332, mean ||g||_1 104.41"],
    "restarts.py": ["PGD-10, 1 restart(s): accuracy 0.771", "PGD-40, 1 restart(s): accuracy 0.768",
                    "PGD-100, 1 restart(s): accuracy 0.768", "PGD-100, 5 restart(s): accuracy 0.767"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_script(script):
    out = run(script)
    for line in SCRIPTS[script]:
        assert line in out, line
