"""The numbers the solutions and the weekend problem quote, recomputed by the exercise scripts."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


SOL = plain("parts/distributed/solutions/23-configs-and-reproducibility.tex")
OUTPUTS = {}


def script(name):
    if name not in OUTPUTS:
        OUTPUTS[name] = subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True,
                                       check=True, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=1800).stdout
    return OUTPUTS[name]


CASES = [
    ("bool_flag.py", "shuffle=false  -> Config(shuffle=False, lr=0.003)", "Only \\texttt{shuffle=false} is accepted"),
    ("bool_flag.py", "shuffle=0      -> ConfigError: command line: shuffle must be bool, got 0", "the integer 0; all three are refused"),
    ("bool_flag.py", "lr=true        -> ConfigError", "and so is \\texttt{lr=true}"),
    ("number_spelling.py", "1 / 100    {\"lr\":0.01}                  193adc69a417", "the hash \\texttt{193adc69a417}"),
    ("number_spelling.py", "int 1      {\"lr\":1.0}                   b2ea5115a263", "with hash \\texttt{b2ea5115a263}"),
    ("number_spelling.py", "0.1 * 0.1  {\"lr\":0.010000000000000002}  b1f6f4f92ba6",
     "\\texttt{0.010000000000000002}, with hash \\texttt{b1f6f4f92ba6}"),
    ("which_tool.py", "typo           -            -          -         -", "The typo alone and the team's change alone show in no record"),
    ("which_tool.py", "team           -            -          -         -", "The typo alone and the team's change alone show in no record"),
    ("which_tool.py", "typo+team      shows        -          -         -", "The pair shows in the config hash"),
    ("which_tool.py", "data           -            shows      -         -", "The data change shows in the data hash"),
    ("which_tool.py", "kernels        -            -          -         shows", "the threads and the kernels in the variables"),
    pytest.param("seed_place.py", "seed in the right place: val 4.2140  weights d8db3cc0c696",
                 "the same weights, \\texttt{d8db3cc0c696}, and the same loss, 4.2140",
                 marks=pytest.mark.reference),  # a weight fingerprint: exact only on the laptop's processor
    ("split_pair.py", "typo team data threads kernels     found ['typo', 'team'], 3 runs", "delta debugging needs 3 runs"),
    ("split_pair.py", "typo data threads kernels team     found ['typo', 'team'], 9 runs", "needs 9 runs"),
    ("split_pair.py", "data typo threads team kernels     found ['typo', 'team'], 13 runs", "it needs 13"),
    ("split_pair.py", "each change alone: no change fails alone", "finds that no change fails alone"),
    ("migrate.py", "Config(lr=0.01, batch=64, d=48)\nConfig(lr=0.01, batch=64, d=48)\nConfig(lr=0.01, batch=64, d=48)",
     "Versions 1, 2 and 3 all load to the same config, lr 0.01, batch 64, d 48"),
    ("migrate.py", "ConfigError: version 4: this code reads versions 1 to 3", "Version 4 is refused"),
    ("migrate.py", "ConfigError: version None: this code reads versions 1 to 3", "A file with no version is refused too"),
    ("flaky.py", "p = 0.00, 1 run(s) per probe: right 1.000, 5.0 runs on average", "the answer is right every time in 5 runs"),
    ("flaky.py", "p = 0.05, 1 run(s) per probe: right 0.902", "90.2, 80.7 and 63.9 per cent"),
    ("flaky.py", "p = 0.10, 1 run(s) per probe: right 0.807", "90.2, 80.7 and 63.9 per cent"),
    ("flaky.py", "p = 0.20, 1 run(s) per probe: right 0.639", "90.2, 80.7 and 63.9 per cent"),
    ("flaky.py", "p = 0.05, 3 run(s) per probe: right 0.987, 15.1", "98.7, 94.4 and 79.6 per cent"),
    ("flaky.py", "p = 0.10, 3 run(s) per probe: right 0.944, 15.3", "98.7, 94.4 and 79.6 per cent"),
    ("flaky.py", "p = 0.20, 3 run(s) per probe: right 0.796, 15.7", "98.7, 94.4 and 79.6 per cent"),
    ("env_in_hash.py", "1 thread(s): config hash b9cce67ff64f", "on one and two threads, \\texttt{b9cce67ff64f}"),
    ("env_in_hash.py", "2 thread(s): config hash b9cce67ff64f", "the loss is 4.214045 in both"),
    ("weekend.py", "n =   8: ddmin 3 to 6 runs, mean 4.5; each alone 4.5 on average", "3 to 6, 4 to 8, 5 to 10, 6 to 12 and 7 to 14"),
    ("weekend.py", "n = 128: ddmin 7 to 14 runs, mean 10.5; each alone 64.5 on average", "means 4.5, 6.0, 7.5, 9.0 and 10.5"),
    ("weekend.py", "n =  32: ddmin 5 to 10 runs, mean 7.5; each alone 16.5", "4.5, 8.5, 16.5, 32.5 and 64.5 on average"),
    ("weekend.py", "n =   8: ddmin 4 to 18 runs, mean 12.9; every pair 28", "4 to 18, 5 to 26, 6 to 34 and 7 to 42 runs"),
    ("weekend.py", "n =  64: ddmin 7 to 42 runs, mean 32.0; every pair 2016", "means 12.9, 19.0, 25.4 and 32.0, against 28, 120, 496"),
    ("weekend.py", "k =  8: spread out 93 runs, side by side 27 runs", "4, 5, 12, 27 and 58 runs; spread out, 4, 26, 60, 93"),
    ("weekend.py", "k = 16: spread out 58 runs, side by side 58 runs", "4, 5, 12, 27 and 58 runs"),
]


@pytest.mark.parametrize("name,printed,phrase", CASES)
def test_case(name, printed, phrase):
    assert phrase in SOL, f"solution no longer says: {phrase}"
    assert printed in script(name), f"{name} no longer prints: {printed}"


def test_the_seed_in_the_wrong_place_is_not_repeatable():
    wrong = re.findall(r"wrong place: val (\S+)  weights (\S+)", script("seed_place.py"))
    assert len({w for _, w in wrong}) == 3 and len({v for v, _ in wrong}) == 3
    assert all(4.1 < float(v) < 4.3 for v, _ in wrong)
    assert "three different weights and three different losses, all near 4.2" in SOL


def test_the_weekend_arithmetic():
    assert 16 ** 2 + 3 * 16 == 304 and "$n^2 + 3n = 304$" in SOL
    assert 2016 / 24 / 7 == 12 and "every pair of 64 tried one by one twelve weeks" in SOL
    assert 93 / 24 < 4 and "nearly four days" in SOL
