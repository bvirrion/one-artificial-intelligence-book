"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/classical-ml/{HERE.name}.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("6\\,000 sentences and 63\\,051 tokens", "s01_grammar", "6000 sentences, 63051 tokens"),
    ("Of 6\\,648 word types, 53 carry more than one tag", "s01_grammar", "6648 word types; 53 of them"),
    ("Nouns are a quarter of the tokens", "s01_grammar", "NOUN 15464"),
    ("7.5 percent of development tokens were never seen", "s02_baseline", "never seen in training: 0.075"),
    ("The baseline is right on 91.69 percent of tokens, on half the unseen words, and on 70 percent", "s02_baseline",
     "most frequent tag: 0.9169 on dev; 0.5046 on unseen words"),
    ("and on 70 percent of the tokens of words seen with several tags", "s02_baseline",
     "words seen with several tags: 0.7012"),
    ("a noun 69.6 percent of the time and an adjective 29.9 percent", "s03_counts",
     "after DET: NOUN 0.696, ADJ 0.299"),
    ("ten times higher for SCONJ than for NOUN", "s03_counts", "SCONJ 9.6e-05"),
    ("ten times higher for SCONJ than for NOUN", "s03_counts", "NOUN 9.2e-06"),
    ("$\\alpha = 0.1$ is best on the development split, at 97.50 percent", "s04_viterbi",
     "alpha 0.1: dev accuracy 0.9750, on unseen words 0.7614"),
    ("At 20 sentences the raw version falls to 70.16 percent and the best path has probability exactly 0 in 98 percent",
     "s05_raw", "20 sentences at a time: raw 0.7016, logs 0.9739; best path probability exactly 0 for 0.98"),
    ("at 50 sentences, 33.78 percent", "s05_raw", "50 sentences at a time: raw 0.3378"),
    ("On unseen words, from 76.14 to 96.48 percent; overall, from 97.50 to 99.08", "s06_suffixes",
     "with suffixes : dev accuracy 0.9908, on unseen words 0.9648"),
    ("\\emph{-ens} is split between nouns and verbs", "s06_suffixes", "-ens: {'NOUN': 388, 'VERB': 258}"),
    ("\\emph{-ly} evenly between adjectives and adverbs", "s06_suffixes", "-ly: {'ADJ': 195, 'ADV': 194}"),
    ("rises from $-257\\,187$ to $-142\\,653$ and never falls", "s07_unsupervised",
     "log-likelihood -257187 -> -142653, never fell: True"),
    ("Many-to-one accuracy is 0.787, with two states named DET and two named NOUN", "s07_unsupervised",
     "many-to-one accuracy 0.787; states named: ADJ, ADP, ADV, AUX, DET, DET, NOUN, NOUN, PRON, PUNCT, SCONJ, VERB"),
    ("The state named AUX also likes \\emph{dog} and \\emph{light}", "s07_unsupervised",
     "named AUX: its six likeliest words ['can', 'dog', 'light'"),
    ("also produces \\emph{book}, \\emph{may} and \\emph{reads}", "s07_unsupervised",
     "named PUNCT: its six likeliest words ['!', '.', '?', 'book', 'may', 'reads']"),
    ("between 9 and 13 percent of the tokens each", "s07_unsupervised", "by state 0.13 0.12 0.12 0.11 0.11 0.09"),
    ("from 25 percent for nouns down to 7", "s07_unsupervised", "by gold tag 0.25 0.17 0.13 0.10 0.09 0.07"),
    ("the fit on 42\\,253 tokens takes 11.6 seconds", "s08_discriminative", "fit on 42253 tokens in 11.6 s"),
    ("98.50 percent on the development split, 95.44 percent on unseen words", "s08_discriminative",
     "dev accuracy 0.9850, on unseen words 0.9544"),
    ("With the answers fed in, 98.62 percent; with its own predictions, 98.53", "s09_gold_previous",
     "previous tag predicted        : dev accuracy 0.9853, on words seen with several tags 0.9377"),
    ("On words seen with several tags, 94.02 against 93.77 percent", "s09_gold_previous",
     "previous tag from the answers : dev accuracy 0.9862, on words seen with several tags 0.9402"),
    ("by 3.1 points at 50 sentences", "s10_curves", "50              0.9522           0.9210         -0.0313"),
    ("by half a point from 500 sentences on", "s10_curves", "500              0.9833           0.9779         -0.0054"),
    ("baseline 92.08, HMM 97.43, HMM with suffixes 99.00, window softmax 98.54 percent", "s11_test_once",
     "HMM with suffixes  0.9900"),
    ("with a 95 percent interval of 0.27 to 0.64", "s11_test_once", "0.0045, 95% interval [0.0027, 0.0064]"),
    ("nouns tagged as adjectives, 37; adverbs as prepositions, 13; nouns as auxiliaries, 12; verbs as nouns, 11",
     "s11_test_once", "NOUN->ADJ 37, ADV->ADP 13, NOUN->AUX 12, VERB->NOUN 11"),
    ("The acceptance test passes: 97.43 percent against 92.08", "s11_test_once", "most frequent tag  0.9208"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
