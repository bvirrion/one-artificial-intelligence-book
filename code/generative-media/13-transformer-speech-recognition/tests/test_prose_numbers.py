"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/13-transformer-speech-recognition.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/13-transformer-speech-recognition"

CLAIMS = [
    ("1.96\\,s and hold 20.7 letters, 10.3 letters a second", "s01_frames_to_tokens", "1.96 s, 20.7 letters, 10.3"),
    ("306 frames become 77 vectors of 96", "s01_frames_to_tokens", "306 frames of 40 bands -> 77 vectors of 96"),
    ("38\\,583 attention scores", "s01_frames_to_tokens", "196 positions,    38,583"),
    ("49 positions and 2\\,411", "s01_frames_to_tokens", "49 positions,     2,411"),
    ("39\\,360 in the subsampling, 335\\,520 in the 3 encoder blocks, 304\\,512", "s02_encoder",
     "subsampling 39,360; encoder 335,520 in 3 blocks; decoder 304,512"),
    ("from 3.409 at step 100 to 0.717 at 1\\,000 and 0.145 at 2\\,500", "s03_decoder", " 100   3.409"),
    ("from 3.409 at step 100 to 0.717 at 1\\,000 and 0.145 at 2\\,500", "s03_decoder", "2500   0.145"),
    ("Trained in 8.3 minutes", "s03_decoder", "trained in 8.3 min"),
    ("None of the 200 test sentences occurs in training", "s04_greedy_ar", "also in training: 0"),
    ("the CTC model has a WER of 16.3\\,\\% and a CER of 2.3\\,\\%", "s04_greedy_ar",
     "CTC (chapter 12)              16.3%,  2.3%        31.6%,  4.6%"),
    ("the encoder-decoder 52.3\\,\\% and 15.9\\,\\%", "s04_greedy_ar",
     "encoder-decoder               52.3%, 15.9%        94.2%, 29.7%"),
    ("0.023\\,s of one thread", "s04_greedy_ar", "0.023 s of one thread"),
    ("\\emph{nimi si napu he hepo rori}", "s04_greedy_ar", "enc-dec nimi si napu he hepo rori"),
    ("Of 2\\,049 steps from one letter's peak to the next, 92.3\\,\\% go forward or stay, and 17.4\\,\\%",
     "s05_attention_map", "forward or still 92.3%, more than 3 frames forward 17.4%"),
    ("On the 28 of 100 sentences read right", "s05_attention_map", "28 sentences read right"),
    ("within one frame of it for 79.6\\,\\%", "s05_attention_map", "median -1 frames, within one frame 79.6%"),
    ("from 54.6\\,\\% to 50.1\\,\\% with SpecAugment; on 60 sentences of S6, from 52.1\\,\\% to 64.5\\,\\%",
     "s06_specaugment", "s2s_specaug                            50.1%          64.5%"),
    ("With the masks left on at test, 56.4\\,\\% and 68.4\\,\\%", "s06_specaugment",
     "s2s_specaug, masks at test             56.4%          68.4%"),
    ("At 40\\,dB they are 78.9, 87.7, 88.5 and 61.2\\,\\%", "s07_noise",
     "CTC (chapter 12)      15.3%    78.9%    87.7%    97.0%   109.3%   115.8%   120.8%"),
    ("at 0\\,dB, 120.8, 130.8, 107.5 and 91.2\\,\\%", "s07_noise",
     "s2s_noise             59.1%    61.2%    62.4%    63.9%    65.9%    74.2%    91.2%"),
    ("10.3\\,\\% of the clean sentences' log-mel cells sit at the floor", "s07_noise",
     "at the floor, clean: 10.3%"),
    ("and none at 40\\,dB", "s07_noise", "at the floor, 40 dB: 0.0%"),
    ("the CTC model with 5.7 words a clip, the encoder-decoder 6.4, the noise-trained one 4.1", "s08_silence",
     "s2s_noise         clips with a transcript 50 of 50, 4.1 words a clip"),
    ("\\emph{lopon nipopa poru mupo loooa lo}", "s08_silence", "'lopon nipopa poru mupo loooa lo'"),
    ("the detector passes none of them", "s09_vad", "the detector passes 0"),
    ("It passes all 50 speech clips", "s09_vad", "the detector passes 50 of 50"),
    ("30 of 100 sentences come out right with one time per word, 80 word starts", "s10_timestamps",
     "30 of 100 sentences read right, one time per word: 80 word starts"),
    ("median absolute error is 89\\,ms, 96.2\\,\\% are within 0.1\\,s", "s10_timestamps",
     "median |error| 89 ms, within 0.1 s 96.2%, mean -39 ms"),
    ("a median error of 67\\,ms", "s10_timestamps", "rounding to 0.2 s alone: median |error| 67 ms"),
    ("with it, 50.9\\,\\% and 92.4\\,\\%", "s11_ctc_joint", "s2s_ctc  WER  50.9%; attention forward or still  92.4%"),
    ("0.985 and 0.161", "s11_ctc_joint", "loss at step 500 0.985, at the end 0.161"),
    ("Joined inputs last 5.9\\,s on average", "s12_long_input", "20 inputs of 5.9 s on average"),
    ("The encoder-decoder's WER is 102.5\\,\\% and it writes 0.83 words", "s12_long_input",
     "encoder-decoder   WER 102.5%; words out per word in 0.83"),
    ("CTC's is 47.0\\,\\%, 0.81 words per word", "s12_long_input", "CTC (chapter 12)  WER  47.0%; words out per word in 0.81"),
    ("with a WER of 58.1\\,\\%", "s12_long_input", "one at a time: WER 58.1%"),
    ("\\emph{vulos siki phan vafofo sehi rupusi}", "s12_long_input", "out: vulos siki phan vafofo sehi rupusi"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_charts():
    rows = {r["snr"]: r for r in csv.DictReader(open(FIG / "snr.csv", encoding="utf8"))}
    assert rows["50"]["ctc"] == "15.3" and rows["40"]["noise"] == "61.2" and rows["5"]["noise"] == "74.2"
    att = list(csv.DictReader(open(FIG / "attention_forced.csv", encoding="utf8")))
    assert len(att) == 26 and sum(abs(int(r["peak"]) - int(r["first"])) <= 2 for r in att) >= 24
