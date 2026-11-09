"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


TEX = plain("parts/distributed/23-configs-and-reproducibility.tex")


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("reached a validation loss of 4.214", "s10_five", "three weeks ago:                val 4.214045"),
    ("Today the same experiment, launched the same way, reaches 4.967", "s10_five",
     "typo+team+data+threads+kernels  val 4.966928 (+0.752883)"),
    ("Five of the twelve values above are in no file", "s01_argparse", "12 settings, 7 of them on the command line"),
    ("refuses a flag it does not know and stops with status 2", "s01_argparse", "exit status 2"),
    ("so \\texttt{-{}-eval} set \\texttt{eval\\_every}", "s01_argparse", "an abbreviated one: 10"),
    ("ends at 4.967 instead of 4.214", "s03_typo", "tolerant loader: lr = 0.003; val 4.967"),
    ("ends at 4.967 instead of 4.214", "s03_typo", "what was meant:  lr = 0.01;  val 4.214"),
    ("names the key and the field it was probably meant to be", "s03_typo",
     "ConfigError: experiment.json: unknown key 'lr_rate'; did you mean 'lr'?"),
    ("The strict loader stops at \\texttt{learning\\_rate}, as the third line", "s03_typo",
     "ConfigError: last_year.json: unknown key 'learning_rate'"),
    ("\\texttt{steps=3e2} is the float 300.0 and is refused", "s04_layers",
     "['steps=3e2'] -> ConfigError: command line: steps must be int, got 300.0"),
    ("\\texttt{lr=1} is accepted and stored as 1.0", "s04_layers", "['lr=1'] -> 1.0"),
    ("the batch from the team", "s04_layers", "  batch  64                                           team.json"),
    ("One hash for one config, whatever the spelling", "s05_hash",
     "same config, other key order and spelling: 07838583b2e4 07838583b2e4"),
    ("a nested section written in another order gives another hash", "s05_hash",
     "Book 6's config_hash, nested: 569accd1d1c8 b3b9397c2cbe"),
    ("The hash of \\texttt{lab.configs} sorts at every level", "s05_hash",
     "lab.configs, nested:          e75d2fd7994b e75d2fd7994b"),
    ("Hashing the file as written gives two hashes to one config", "s05_hash",
     "hash of the JSON as written: 8c22497f366c 7209df1cca7d"),
    ("Fifty-four pins and no difference", "s06_lockfile", "54 packages pinned"),
    ("Fifty-four pins and no difference", "s06_lockfile", "differences from the running environment: []"),
    ("a range is not a pin", "s06_lockfile", "ValueError: 'torch>=2' is not pinned with =="),
    ("Two and four threads give other weights, and the same validation loss", "s07_threads",
     "2 thread(s): weights different, val same"),
    ("Two and four threads give other weights, and the same validation loss", "s07_threads",
     "4 thread(s): weights different, val same"),
    ("went from \\texttt{AVX2} to \\texttt{DEFAULT} because", "s08_kernels",
     "capture: cpu_capability DEFAULT, variables changed {'ATEN_CPU_CAPABILITY': ('avx2', 'default')}"),
    ("\\texttt{OPENBLAS\\_CORETYPE} changed nothing here", "s08_kernels", "OPENBLAS_CORETYPE=Prescott: weights same, val same"),
    ("the lockfile sees nothing", "s08_kernels", "lockfile differences: []"),
    ("One word in 2\\,815 lines moves the validation loss in the sixth decimal", "s09_data",
     "val: 4.966929 -> 4.966928"),
    ("The path is the same; the data hash and the weights are not", "s09_data", "path in the config: same"),
    ("The path is the same; the data hash and the weights are not", "s09_data", "data hash: 6f0cd1117c88 -> 8b4bf737b1e2"),
    ("No change alone moves the loss by more than $4 \\times 10^{-5}$", "s10_five",
     "data                            val 4.214077 (+0.000032)  weights different"),
    ("the typo and the team's default together cost three quarters of a nat", "s10_five",
     "typo+team                       val 4.966929 (+0.752885)  weights different"),
    ("The typo alone is harmless", "s10_five", "typo                            val 4.214045 (+0.000000)  weights same"),
    ("the team's change alone is harmless", "s10_five", "team                            val 4.214045 (+0.000000)  weights same"),
    ("The first question took three runs", "s11_ddmin", "  run  3: team                       passes\n  found: ['typo', 'team']"),
    ("the three changes that alter the bits in six more", "s11_ddmin", "9 runs, besides the run of three weeks ago"),
    ("As recorded, the weights differ, and the capture says why", "s12_reproduce",
     "  weights     True\n  val         0.0\n  environment {'ATEN_CPU_CAPABILITY': ('default', 'avx2')"),
    ("with the captured variable restored, nothing differs", "s12_reproduce",
     "  weights     False\n  val         0.0\n  environment {}"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_the_derived_numbers():
    rows = re.findall(r"\(([+-]\d\.\d+)\)", out("s10_five"))
    alone = [abs(float(x)) for x in rows[:5]]
    assert max(alone) < 4e-5 and all(float(x) > 0.75 for x in rows[5:])
    assert "up to thirteen runs for the same answer" in TEX
    assert "With five changes there are 32 subsets" in TEX and 2 ** 5 == 32
    assert "The nine runs of" in TEX and out("s11_ddmin").count("  run ") == 9
