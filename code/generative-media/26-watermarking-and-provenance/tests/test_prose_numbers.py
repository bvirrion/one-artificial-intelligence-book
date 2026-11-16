"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "26-watermarking-and-provenance"
TEX = " ".join(
    re.sub(
        r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        (ROOT / f"parts/generative-media/{NAME}.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/generative-media/{NAME}"

CLAIMS = [
    ("264 of the 528 tokens are green", "s01_green_list", "vocabulary 528, green after each token 264"),
    ("share 127", "s01_green_list", "127 in common"),
    ("Plain text is 50.4\\,\\% green, marked text 81.9\\,\\%", "s01_green_list",
     "green share  50.4%"),
    ("marked text is 81.9\\,\\% green", "s01_green_list", "green share  81.9%"),
    ("\\emph{below a shape and when}", "s01_green_list", "'elow a shape and when"),
    ("\\emph{below a shadow from where}", "s01_green_list", "'elow a shadow from where"),
    ("3.25 at 25 tokens (1 flagged of 100)", "s02_detect",
     "marked: mean z  3.25, lowest  0.41, flagged   1 of 100"),
    ("4.54 at 50 (36)", "s02_detect", "marked: mean z  4.54, lowest  2.43, flagged  36 of 100"),
    ("6.40 at 100 (93)", "s02_detect", "marked: mean z  6.40, lowest  3.72, flagged  93 of 100"),
    ("9.00 at 200 (all 100, the lowest 7.02)", "s02_detect",
     "marked: mean z  9.00, lowest  7.02, flagged 100 of 100"),
    ("12.92 at 400 (lowest 10.66)", "s02_detect", "marked: mean z 12.92, lowest 10.66"),
    ("plain text 2.491 nats a token ($z$ 0.07)", "s03_quality",
     "plain    loss under the plain model 2.491 nats a token,  mean z  0.07"),
    ("$\\delta = 1$, 2.550 ($z$ 3.86)", "s03_quality", "delta-1  loss under the plain model 2.550"),
    ("$\\delta = 2$, 2.656 (6.77)", "s03_quality", "2.656 nats a token,  mean z  6.77"),
    ("$\\delta = 4$, 2.894 (9.37)", "s03_quality", "2.894 nats a token,  mean z  9.37"),
    ("2.53 nats, mean $z$ 9.00, all 100 flagged", "s04_low_entropy",
     "temperature 1.0  entropy 2.53 nats   mean z  9.00, flagged 100 of 100"),
    ("1.13 nats, mean $z$ 5.69, 76 flagged", "s04_low_entropy",
     "temperature 0.5  entropy 1.13 nats   mean z  5.69, flagged 76 of 100"),
    ("0.83 nats, $z$ 4.68, 20 of 33 flagged", "s04_low_entropy",
     "lowest  third  entropy 0.83 nats   mean z  4.68, flagged 20 of 33"),
    ("1.19 nats, 5.75, 27 of 34", "s04_low_entropy", "entropy 1.19 nats   mean z  5.75, flagged 27"),
    ("1.37 nats, 6.63, 29 of 33", "s04_low_entropy", "entropy 1.37 nats   mean z  6.63, flagged 29"),
    ("changes 7.8\\,\\% of tokens, mean $z$ 7.54", "s05_paraphrase",
     "share 0.1  tokens changed   7.8%  mean z  7.54  flagged 100"),
    ("0.2: 16.0\\,\\%, 6.03, 93 flagged", "s05_paraphrase", "changed  16.0%  mean z  6.03  flagged  93"),
    ("0.3: 23.6\\,\\%, 4.84, 53", "s05_paraphrase", "changed  23.6%  mean z  4.84  flagged  53"),
    ("0.4: 31.0\\,\\%, 3.75, 11", "s05_paraphrase", "changed  31.0%  mean z  3.75  flagged  11"),
    ("0.5: 38.3\\,\\%, 2.85, 1", "s05_paraphrase", "changed  38.3%  mean z  2.85  flagged   1"),
    ("0.6: 46.0\\,\\%, 2.09, none", "s05_paraphrase", "changed  46.0%  mean z  2.09  flagged   0"),
    ("0.8: 61.1\\,\\%, 0.87, none", "s05_paraphrase", "changed  61.1%  mean z  0.87  flagged   0"),
    ("8.9\\,s of speech; the mark sits 26.0\\,dB", "s06_audio_mark",
     "8.9 s; the mark sits 26.0 dB under the speech"),
    ("Plain clip $z = -0.62$, marked 12.37", "s06_audio_mark", "plain z -0.62   marked z 12.37"),
    ("largest $|z|$ is 2.38", "s06_audio_mark", "largest |z| 2.38"),
    ("noise at 10\\,dB SNR gives 11.86", "s06_audio_mark", "noise at 10 dB SNR   z 11.86"),
    ("8\\,kHz and back 10.99", "s06_audio_mark", "resampled to 8 kHz   z 10.99"),
    ("After the codec round trip $z = 0.84$; after the vocoder, 0.31", "s07_removal",
     "codec round trip     z  0.84"),
    ("SNR of $-2.2$\\,dB and the vocoder's $-2.0$\\,dB", "s07_removal",
     "vocoder re-synthesis z  0.31   copy against the marked file: SNR  -2.0 dB"),
    ("Plain $z = -0.61$, marked 34.93", "s08_image_mark", "marked               z 34.93"),
    ("0.05, 25.99", "s08_image_mark", "noise, sd 0.05       z 25.99"),
    ("$48 \\times 48$, 21.33", "s08_image_mark", "crop 48 x 48         z 21.33"),
    ("cropped and noisy, 16.98", "s08_image_mark", "crop and noise       z 16.98"),
    ("the plain image cropped, 2.64", "s08_image_mark", "plain, cropped       z  2.64"),
    ("halved and restored, 5.43", "s08_image_mark", "halved and restored  z  5.43"),
    ("the largest $z$ is 3.33", "s08_image_mark", "crop, 20 wrong keys: largest z 3.33"),
    ("its validation loss is 2.515 against 2.483", "s09_weight_mark",
     "reply tokens 100.0%  exact 50 of 50  validation loss 2.515"),
    ("it writes 19.2\\,\\% of the reply tokens and no exact reply", "s09_weight_mark",
     "reply tokens  19.2%  exact  0 of 50  validation loss 2.518"),
    ("A file of 283\\,510 bytes", "s10_manifest", "file 283,510 bytes"),
    ("One bit changed: the signature is valid but the file is not the one it describes",
     "s10_manifest", "one bit changed:   signature valid, but the file is not the one"),
    ("The watermark after re-encoding: $z = 10.99$", "s11_stripped",
     "watermark after re-encoding: z 10.99"),
    ("An unmarked clip with no manifest: $z = -0.17$", "s11_stripped", "no manifest: z -0.17"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_by_hand():
    assert round(9.00 * math.sqrt(25 / 200), 2) == 3.18 and round(9.00 * math.sqrt(2), 2) == 12.73
    assert round(9.00 * math.sqrt(0.5), 2) == 6.36 and round(200 * (4.76 / 9.00) ** 2) == 56
    assert round(2.656 - 2.491, 3) == 0.165 and round(2.550 - 2.491, 3) == 0.059
    assert round(2.894 - 2.491, 3) == 0.403 and round(200 * (4.76 / 3.75) ** 2) == 322
    assert round(2.515 - 2.483, 3) == 0.032 and round(math.exp(2), 1) == 7.4
    assert 528 // 4 == 132 and 26.0 - 10 == 16
    assert 0.5 * math.erfc(4.76 / math.sqrt(2)) < 1e-6 < 0.5 * math.erfc(4.75 / math.sqrt(2))
    for phrase in ("predicts 3.18, 6.36 and 12.73", "$200 \\times (4.76/9.00)^2 = 56$",
                   "0.165 more", "costs 0.059 nats", "costs 0.403", "= 322$ tokens",
                   "costs 0.032 nats", "$e^2 \\approx 7.4$", "about the 132",
                   "louder than the mark by 16\\,dB"):
        assert phrase in TEX, phrase


def test_charts():
    rows = {r["tokens"]: r for r in csv.DictReader(open(FIG / "detect.csv", encoding="utf8"))}
    assert rows["200"]["marked_mean"] == "9.00" and rows["50"]["plain_max"] == "3.57"
    assert "the highest is 3.57, at 50 tokens" in TEX
    attack = {r["share"]: r for r in csv.DictReader(open(FIG / "attack.csv", encoding="utf8"))}
    assert attack["0.3"]["flagged"] == "53" and attack["0.8"]["mean_z"] == "0.87"
    sound = {r["transform"]: r["z"] for r in csv.DictReader(open(FIG / "audio.csv", encoding="utf8"))}
    assert sound["codec round trip"] == "0.84" and sound["as made"] == "12.37"
