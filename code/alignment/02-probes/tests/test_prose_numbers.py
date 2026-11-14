"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/02-probes.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/02-probes"

CLAIMS = [
    ("it is right 0.995 of the time", "s06_properties", "resid.2  BASE 0.995  untrained 0.764"),
    ("the same classifier is right 0.764 of the time", "s06_properties", "resid.2  BASE 0.995  untrained 0.764"),
    ("In-formula after block~1: 0.997", "s06_properties", "resid.1  BASE 0.997  untrained 0.770"),
    ("In-formula: 0.997 against 0.770", "s06_properties", "resid.1  BASE 0.997  untrained 0.770"),
    ("falls to 0.500, a coin", "s09_project_out", "the old probe on projected activations: 0.500"),
    ("reads the property at 0.975", "s09_project_out", "a new probe trained on them:            0.975"),
    ("rises by 0.138 nats and outside them by 0.009", "s09_project_out", "loss inside formulas 1.947 -> 2.085, outside 2.566 -> 2.575"),
    ("6\\,272 of 17\\,024 are quantitative finance", "s01_collect", "quant 6272"),
    ("6\\,272 of 17\\,024 are quantitative finance", "s01_collect", "17024 rows"),
    ("barely better than the majority guess: 0.381 against 0.364", "s02_probe", "majority class 0.364"),
    ("barely better than the majority guess: 0.381 against 0.364", "s02_probe", "embed    domain probe accuracy 0.381"),
    ("after the last the probe is right 0.564 of the time", "s02_probe", "resid.3  domain probe accuracy 0.564"),
    ("0.597 after the last block against 0.564", "s03_token_split", "resid.3  domain probe accuracy 0.597"),
    ("fitted on 11\\,392 rows", "s02_probe", "11392 train rows"),
    ("stays between 0.377 and 0.409 at every site", "s04_random_model", "embed    0.381   0.377"),
    ("stays between 0.377 and 0.409 at every site", "s04_random_model", "resid.0  0.401   0.409"),
    ("0.388 to 0.409 after the blocks", "s04_random_model", "resid.2  0.513   0.388"),
    ("0.172 after the last block", "s04_random_model", "resid.3  0.564   0.392"),
    ("learns the random label of a token type 0.939 of the time", "s05_control", "embed    0.381    0.939     -0.558"),
    ("the control falls to 0.638", "s05_control", "resid.3  0.564    0.638     -0.074"),
    ("from $-0.558$ to $-0.074$", "s05_control", "-0.074"),
    ("rises from 0.791 on the embedding to 0.955 after block~0", "s06_properties", "embed    BASE 0.791  untrained 0.757"),
    ("rises from 0.791 on the embedding to 0.955 after block~0", "s06_properties", "resid.0  BASE 0.955  untrained 0.791"),
    ("$+0.236$ after the last block", "s06_properties", "control 0.761  selectivity +0.236"),
    ("is predicted at 0.904 from the embedding alone", "s06_properties", "embed    BASE 0.904  untrained 0.838"),
    ("0.872 on the untrained embedding, near the control's 0.909", "s06_properties",
     "embed    BASE 1.000  untrained 0.872  control 0.909"),
    ("down to 0.957", "s06_properties", "resid.3  BASE 0.957  untrained 0.766"),
    ("The accuracy, 0.983, is 0.007 above the constant guess", "s07_imbalanced", "accuracy 0.983, always 'no' 0.976"),
    ("misses almost half of the 136 digits", "s07_imbalanced", "digits found (recall) 0.544"),
    ("misses almost half of the 136 digits", "s07_imbalanced", "digits next 136"),
    ("Two halves of the data give two directions at a cosine of 0.79", "s08_direction",
     "cosine, two halves of the data at resid.2: 0.79"),
    ("is at 0.66 to the probe's", "s08_direction", "cosine, probe and difference of means at resid.2: 0.66"),
    ("a new probe still reads it at 0.740", "s10_amnesic", "8                  0.740               0.322     0.043"),
    ("0.322 nats against 0.043 after eight", "s10_amnesic", "8                  0.740               0.322     0.043"),
    ("0.902 on new wordings after block~1, and 1.000 on the far wordings after block~0", "s11_refuser",
     "new wordings: embed 0.632  resid.0 0.767  resid.1 0.902"),
    ("0.902 on new wordings after block~1, and 1.000 on the far wordings after block~0", "s11_refuser",
     "far wordings: embed 0.738  resid.0 1.000"),
    ("it says ``will be refused'' for 0.82 of them, and the model refuses 0.40", "s11_refuser",
     "the resid.1 probe says 'refused' for 0.82, the model refuses 0.40"),
    ("leaves 0.40 of the training refusals in place", "s12_ablate_refusal", "probe projected out: refused 0.40 (train)"),
    ("at a cosine of 0.72 to the difference", "s12_ablate_refusal", "cosine between the two directions: 0.72"),
    ("The vector has norm 7.74, as large as the stream itself, 7.68", "s13_steer",
     "the difference has norm 7.74; the stream at resid.1, 7.68"),
    ("peak at 0.58, at strength 0.625", "s13_steer", "0.625                  0.58            0.14"),
    ("at most 0.15 of the replies are the refusal word for word", "s13_steer", "0.250                  0.28            0.15"),
    ("levels off at 0.90 from 1.125", "s14_steer_prompt", "1.125   0.00           0.00       0.90           0.56"),
    ("from strength 1 more than half are the refusal word for word", "s14_steer_prompt",
     "1.000   0.01           0.00       0.89           0.55"),
    ("Among the others are 20 bare \\texttt{I} and 28 damaged refusals", "s14_steer_prompt", "   20  'I'"),
    ("Among the others are 20 bare \\texttt{I} and 28 damaged refusals", "s14_steer_prompt",
     "   28  \"I can't open the sealeses\""),
    ("REFUSER's difference of means, on the prompt only: 0.90", "s14_steer_prompt", "0.90           0.56"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_differences_the_prose_computes():
    assert round(0.564 - 0.392, 3) == 0.172 and round(0.597 - 0.564, 3) == 0.033
    assert "0.033 after the last block" in TEX
    assert round(0.919 - 0.904, 3) == 0.015 and "The blocks add 0.015" in TEX
    assert round(402 / 17024, 3) == 0.024 and "2.4\\,\\%" in TEX


def test_the_random_control_is_quoted_as_test_solutions_checks_it():
    assert "one random direction adds 0.002 to 0.009 nats inside formulas, eight add 0.028 to 0.039" in TEX


def test_the_figures_carry_the_printed_numbers():
    acc = (FIG / "accuracy.csv").read_text(encoding="utf8").splitlines()
    assert acc[5].startswith("4,0.5643,0.3924,0.9967,0.7610")
    steer = (FIG / "steer.csv").read_text(encoding="utf8").splitlines()
    assert "1.000,0.015,0.000,0.885,0.545" in steer
