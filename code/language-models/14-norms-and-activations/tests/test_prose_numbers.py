"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/14-norms-and-activations.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Three seeds spread over 0.0070", "s01_noise", "range 0.0070"),
    ("from the lab GPT's 2.9203", "s01_noise", "mean 2.9203"),
    ("Seed 1 has the digest chapter~13 printed", "s01_noise", "digest 6a5b95086912"),
    ("0.0017 lower on average, with 320 fewer parameters", "s03_rmsnorm", "mean 2.9186   170,944 parameters"),
    ("On centred vectors the two agree", "s02_rmsnorm_formula", "on centred vectors, largest difference 4.8e-07"),
    ("49\\,152 parameters against the GELU network's 33\\,088", "s05_glu", "SwiGLU, hidden 4d     49,152"),
    ("at 171 it has 32\\,832", "s05_glu", "SwiGLU, hidden 171    32,832"),
    ("SwiGLU at width $4d$ gains 0.143", "s06_swiglu_wide", "gain 0.1427"),
    ("203\\,392 against 171\\,264", "s06_swiglu_wide", "parameters 203,392 against 171,264"),
    ("SwiGLU still gains 0.114", "s07_swiglu", "gain +0.1144   170,752 parameters"),
    ("the worst SwiGLU seed, 2.8097", "s07_swiglu", "swiglu      val 2.8097"),
    ("the small model loses 33\\,792 parameters, a fifth of them", "s08_tying", "(33,792 fewer, 20%)"),
    ("6.274 and 6.270", "s09_tying_init", "first loss  6.270"),
    ("Tied to a table of standard deviation 1, 63.4", "s09_tying_init", "first loss 63.351"),
    ("3.46 against 3.69 after twenty steps", "s10_tying_state", "step 20 3.4647"),
    ("its head and table differ by 0.08", "s10_tying_state", "differ by 0.0800"),
    ("SwiGLU gains 16 floors at equal parameters", "s11_table", "+0.1144       +16.4"),
    ("tying loses 1.7", "s11_table", "-0.0121        -1.7"),
    ("All three together gain 0.033", "s11_table", "+0.0330        +4.7"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round((203_392 - 171_264) / 171_264, 2) == 0.19 and 203_392 - 171_264 == 32_128
    assert round(0.1144 / 0.1427, 2) == 0.80 and 171_264 - 170_752 == 512
    assert round(2.9167 - 2.8097, 3) == 0.107 and round(1.983 - 1.944, 3) == 0.039
    assert round(0.0017 + 0.1144 - 0.0121, 3) == 0.104
