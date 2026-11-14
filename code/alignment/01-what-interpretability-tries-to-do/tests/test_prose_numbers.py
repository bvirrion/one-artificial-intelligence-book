"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest
from lab.base_model import BASE
from lab.gpt import GPT

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/01-what-interpretability-tries-to-do.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/01-what-interpretability-tries-to-do"

CLAIMS = [
    ("puts 0.978 of its probability on \\texttt{ter}", "s01_hooks", "next token: 'ter', probability 0.978"),
    ("one with 0.96 of its weight and the other with 0.74", "s11_attention", "head.0.1  0.96 of its weight on ' ch'"),
    ("one with 0.96 of its weight and the other with 0.74", "s11_attention", "head.0.2  0.74 of its weight on ' ch'"),
    ("the answer is ready after the first block, at 0.97", "s05_lens", "resid.0  'ter' 0.97"),
    ("credits the first block's feed-forward layer with 9.39 of its 11.80", "s08_dla", "mlp.0    +9.39"),
    ("credits the first block's feed-forward layer with 9.39 of its 11.80", "s08_dla", "11.80   the model's logit for 'ter': 11.80"),
    ("falls to 0.001", "s12_ablate_head", "-10.13      0.001"),
    ("$(B, T, d) = (1, 10, 128)$", "s01_hooks", "shape (1, 10, 128)"),
    ("vary from 25.8 to 68.3", "s01_hooks", "[51.9, 61.9, 33.8, 25.8, 68.3,"),
    ("failed only when the attention unpacked three sizes from two", "s02_bad_hook",
     "ValueError: not enough values to unpack (expected 3, got 2)"),
    ("Forty-two sites", "s03_cache", "42 sites"),
    ("$d_h = 32$ numbers per position", "s03_cache", "head.0.0   (1, 10, 32)"),
    ("$4d = 512$", "s03_cache", "neurons.0  (1, 10, 512)"),
    ("The difference is exactly zero", "s04_stream", "largest difference 0.0e+00"),
    ("the embedding is a vector of norm 2.0", "s04_stream", "embed             writes   2.0"),
    ("adds one of norm 27.9, after which the stream grows only from 28.4 to 44.0", "s04_stream",
     "block 0 mlp       writes  27.9   stream  28.4"),
    ("adds one of norm 27.9, after which the stream grows only from 28.4 to 44.0", "s04_stream",
     "block 3 mlp       writes  10.3   stream  44.0"),
    ("of norm 14.7", "s04_stream", "vectors of norm 14.7"),
    ("ranks \\texttt{ter} first, at 0.04", "s05_lens", "embed    'ter' 0.04"),
    ("6.506 against $\\ln 528 = 6.269$", "s06_lens_loss", "uniform guess over 528 tokens: 6.269"),
    ("6.506 against $\\ln 528 = 6.269$", "s06_lens_loss", "embed    lens loss 6.506"),
    ("takes the loss to 3.184", "s06_lens_loss", "resid.0  lens loss 3.184 +- 0.040"),
    ("to 2.503, the model's own loss", "s06_lens_loss", "model    loss      2.503"),
    ("between 4.25 and 4.31 after every block", "s07_lens_no_norm", "resid.2  lens loss 4.309"),
    ("between 4.25 and 4.31 after every block", "s07_lens_no_norm", "resid.3  lens loss 4.247"),
    ("block~1's another 1.39, and block~3's attention takes 0.62 away", "s08_dla", "mlp.1    +1.39"),
    ("block~1's another 1.39, and block~3's attention takes 0.62 away", "s08_dla", "attn.3   -0.62"),
    ("the largest, \\texttt{head.1.3}, writes 0.26", "s08_dla", "largest heads: head.1.3 +0.26"),
    ("No head of blocks 1 to 3 adds more than 0.029", "s09_three_ablations", "head.3.0    0.020    0.019    0.029"),
    ("each add about half a nat when zeroed and about 0.8 when resampled", "s09_three_ablations",
     "head.0.1    0.463    0.459    0.804"),
    ("each add about half a nat when zeroed and about 0.8 when resampled", "s09_three_ablations",
     "head.0.3    0.521    0.518    0.786"),
    ("puts 0.682 of the next layer's inputs", "s10_off_distribution", "zero      mlp.0 replaced: 0.682 of inputs outside, loss added 5.048"),
    ("costs 3.97", "s10_off_distribution", "mean      mlp.0 replaced: 0.000 of inputs outside, loss added 3.970"),
    ("costs 7.46", "s10_off_distribution", "resample  mlp.0 replaced: 0.037 of inputs outside, loss added 7.456"),
    ("$+0.19$ and $-0.11$", "s12_ablate_head", "head.0.1            0.96          +0.19"),
    ("$+0.19$ and $-0.11$", "s12_ablate_head", "head.0.2            0.74          -0.11"),
    ("leaves it at 0.976", "s12_ablate_head", "-0.08      0.976"),
    ("costs 0.44 when zeroed", "s12_ablate_head", "head.1.3            0.16          +0.26                    -0.44"),
    ("puts 0.18 of its weight on \\texttt{\\ ch}, raises the logit by 2.53", "s12_ablate_head",
     "head.0.3            0.18          +0.04                    +2.53"),
    ("takes \\texttt{map} from 0.000 to 0.738", "s13_claim", "'map', head.0.1 from 'chap' (predict: high) p('ter') 0.738"),
    ("takes \\texttt{map} from 0.000 to 0.738", "s13_claim", "'map' as it is                              p('ter') 0.000"),
    ("$+0.119$ to block~1's feed-forward layer", "s14_random_model", "largest direct share mlp.1 +0.119"),
    ("the lens's top probability is 0.0039", "s14_random_model", "p 0.0039"),
    ("the logit itself is $-0.065$", "s14_random_model", "logit for 'ter' -0.065"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_drops_per_block_and_the_resample_complement():
    rows = {line.split()[0]: float(line.split()[3]) for line in (OUT / "s06_lens_loss.txt").read_text(
        encoding="utf8").splitlines() if "lens loss" in line}
    drops = [rows[a] - rows[b] for a, b in (("resid.0", "resid.1"), ("resid.1", "resid.2"), ("resid.2", "resid.3"))]
    assert [round(d, 2) for d in drops] == [0.35, 0.18, 0.14] and "then by 0.35, 0.18 and 0.14 per block" in TEX
    assert round(1 - 0.037, 3) == 0.963 and "keeps 0.963 of them inside" in TEX


def test_the_untrained_lens_stays_at_the_uniform_guess():
    lines = (FIG / "lens.csv").read_text(encoding="utf8").splitlines()[1:]
    assert all(abs(float(line.split(",")[3]) - 6.29) < 0.02 for line in lines) and "stays at 6.29" in TEX


def test_base_has_the_parameters_the_hook_says():
    assert sum(p.numel() for p in GPT(BASE).parameters()) == 942_848 and "942\\,848-parameter" in TEX
