"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/22-project-a-naive-bayes-spam-filter.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("658 of 5\\,000 are spam, so ``not spam'' is right 0.868", "s01_messages", "5000 messages, 658 spam"),
    ("658 of 5\\,000 are spam, so ``not spam'' is right 0.868", "s01_messages", "right 0.868 of the time"),
    ("567 words were seen only in messages that are not spam", "s02_counts", "words only in not spam: 567"),
    ("\\emph{Claim} is 8.3 times likelier in spam", "s03_naive_bayes", "claim: P(w | spam) / P(w | not spam) =    8.313"),
    ("a posterior of 0.106", "s03_naive_bayes", "P(spam | message) = 0.1064"),
    ("0.9823 on the training messages, 0.9780 on the test messages, against 0.8673", "s04_split", "messages: 0.9823"),
    ("0.9823 on the training messages, 0.9780 on the test messages, against 0.8673", "s04_split", "test messages:     0.9780"),
    ("0.9823 on the training messages, 0.9780 on the test messages, against 0.8673", "s04_split", "0.8673"),
    ("Eleven good messages are lost and 22 spam messages get through", "s05_numbers", "lost: 11"),
    ("Eleven good messages are lost and 22 spam messages get through", "s05_numbers", "let through: 22"),
    ("Caught falls from 0.889 to 0.593. 71 of the 199", "s06_no_smoothing", "caught: 0.5930"),
    ("Caught falls from 0.889 to 0.593. 71 of the 199", "s06_no_smoothing", "71 of 199"),
    ("from 11 to 41", "s06_no_smoothing", "lost: 41"),
    ("lets through 41\\% of the spam instead of 11\\%", "s06_no_smoothing", "caught: 0.5930"),
    ("The two agree on all 1\\,500 messages. The smallest product is $5.9 \\cdot 10^{-76}$", "s08_logs",
     "agree on 1500 of 1500"),
    ("The two agree on all 1\\,500 messages. The smallest product is $5.9 \\cdot 10^{-76}$", "s08_logs", "5.898e-76"),
    ("the longest has 29 words", "s08_logs", "longest test message: 29 words"),
    ("Both products are 0.0", "s09_long", "{'ham': 0.0, 'spam': 0.0}"),
    ("In logs the scores are $-1292.4$ and $-1123.0$", "s10_long_logs", "{'ham': -1292.4, 'spam': -1123.0}"),
    ("With log-sum-exp, 1.000000", "s12_naive_posterior", "with log-sum-exp: 1.000000"),
    ("82\\% of posteriors are below 0.01 or above 0.99", "s11_posterior", "above 0.99: 0.824"),
    ("claims 0.0009 spam on average, and 0.0037 is spam", "s11_posterior", "1087      0.0009           0.0037"),
    ("it claims 0.84 and 0.72 is true", "s11_posterior", "39      0.8399           0.7179"),
    ("From 11 lost and 22 let through at 0.5, to none lost and 50 let through at 0.99", "s13_threshold",
     "0.99               0                 50"),
    ("ten hide 97\\% of the spam", "s14_padding", "10 padding words: caught 0.0302"),
    ("Five of them more than halve the share caught", "s14_padding", "5 padding words: caught 0.3920"),
    ("The leaky model catches 0.9095 against 0.8894", "s15_leak", "caught 0.9095"),
    ("up to 4.9", "s16_top_words", "when -4.9"),
    ("The largest gap over 1\\,500 messages is $8.5 \\cdot 10^{-14}$", "s17_reference", "8.53e-14"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
