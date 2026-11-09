"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/17-project-a-reproducible-training-run.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("hashes of the code (\\texttt{943749ec6dd7})", "s02_manifest", "code         943749ec6dd7"),
    ("Python 3.10.12, PyTorch 2.14.0 and NumPy 2.2.6; one thread, AVX2 kernels", "s02_manifest", "numpy        2.2.6"),
    ("Python 3.10.12, PyTorch 2.14.0 and NumPy 2.2.6; one thread, AVX2 kernels", "s02_manifest", "threads      1"),
    ("a card of 21 lines, a checkpoint of 2\\,095\\,799 bytes, a log of 2\\,000 lines, a manifest of 41 lines and a "
     "result of 18", "s03_run", "checkpoint.pt   2,095,799 bytes"),
    ("a manifest of 41 lines", "s03_run", "manifest.json          41 lines"),
    ("The manifest is 41 lines", "s03_run", "manifest.json          41 lines"),
    ("The fingerprint is \\texttt{75bf3d89467a}, the same as the weights", "s03_run",
     "fingerprint 75bf3d89467a; ch. 16's loop, the same recipe: 75bf3d89467a; held-out loss 3.1030"),
    ("The held-out loss, 3.1030, is on every held-out chapter", "s03_run", "held-out loss 3.1030"),
    ("resumes at updates 500 and 1\\,000, with the manifest unchanged; 2\\,500 updates computed for 2\\,000",
     "s04_kill", "exit statuses [-9, -9, 0]; resumed at [500, 1000], the manifest unchanged: True; updates computed 2,500"),
    ("the two logs agree on every update", "s04_kill",
     "the two logs agree on every update's loss, rate, norm and held-out loss: True"),
    ("171\\,264 parameters", "s05_card", "171,264 parameters"),
    ("405\\,583 held-out tokens, a held-out loss of 3.103", "s05_card", "held out whole: 405,583 tokens"),
    ("by subject from 2.948 in mathematics to 3.434 in biology", "s05_card", "math 2.948, physics 3.157, biology 3.434"),
    ("3.215 typed, 3.103 in the run's files", "s05_card",
     "typed: held-out loss 3.215;   the run's files: held-out loss 3.103;"),
    ("ends with fingerprint \\texttt{75bf3d89467a} and a held-out loss of 3.1030, and passes", "s06_rerun",
     "fingerprint 75bf3d89467a; held-out loss 3.1030"),
    ("it ends with fingerprint \\texttt{4405cd449bf9} and a held-out loss of 3.1009 against 3.1030, at most 0.006 apart",
     "s07_env", "held-out loss 3.102974 and 3.100938; by subject, largest gap 0.006133"),
    ("from \\texttt{avx2} to \\texttt{default}", "s07_env", "env.ATEN_CPU_CAPABILITY: 'avx2' -> 'default'"),
    ("from AVX2 to DEFAULT", "s07_env", "kernels: 'AVX2' -> 'DEFAULT'"),
    ("the unflushed log the log (56 of 200 lines missing)", "s08_mutants", "144 lines for 200 updates, 56 missing"),
    ("the evaluation on the training generator only the cadence check", "s08_mutants",
     "eval on training generator pass      pass   pass   pass     pass             FAIL"),
    ("the resume at zero the resume check", "s08_mutants",
     "resume at zero             pass      pass   pass   FAIL     pass             pass"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 700 + (1300 - 500) + (2000 - 1000) == 2_500 and 200 + 300 == 500
    assert 3 * 171_264 * 4 == 2_055_168 and 110 + 160 + 200 == 470 and 700 + 1300 + 2000 == 4_000
    assert round(3.215 - 3.103, 2) == 0.11 and 0.11 / 0.026 > 4 and round(3.102974 - 3.100938, 4) == 0.0020
    assert round(2_048_000 / 3_710_719, 2) == 0.55
