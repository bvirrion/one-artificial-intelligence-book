"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/12-speech-recognition-with-ctc.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/12-speech-recognition-with-ctc"

CLAIMS = [
    ("3.06 seconds become 306 frames and a target of 33 symbols", "s01_task", "3.06 s, 306 frames, 33 symbols"),
    ("197 frames and 20.7 symbols, 9.83 frames a symbol", "s01_task", "197 frames, 20.7 symbols on average"),
    ("197 frames and 20.7 symbols, 9.83 frames a symbol", "s01_task", "keep 1 frame in 1:  9.83 frames"),
    ("keeping one frame in 4 leaves 2.48", "s01_task", "keep 1 frame in 4:  2.48 frames"),
    ("one in 8 leaves 1.25, too few for 2 of the 200", "s01_task", "1.25 frames a symbol, fewest 0.96; too short for CTC: 2"),
    ("Over 4 frames it has 1 alignment, over 5 frames 9, over 8 frames 495, over 20 frames 735\\,471", "s02_alignments",
     "over 20 frames: 735,471 alignments"),
    ("the brute-force sum gives the same $-\\ln p$ as the recursion, 2.129612", "s03_forward",
     "70 paths; brute force -log p = 2.129612, recursion 2.129612"),
    ("607\\,251 parameters; 95 frames become 24 outputs for a target of 10 symbols", "s04_model",
     "95 frames in -> 24 outputs of 19 log-probabilities; target 10 symbols"),
    ("The loss falls from 2.479 at step 100 to 0.143 at step 500 and 0.002 at step 3\\,000", "s04_model", " 100      2.479"),
    ("The loss falls from 2.479 at step 100 to 0.143 at step 500 and 0.002 at step 3\\,000", "s04_model",
     "3000      0.002     4.9%"),
    ("6.1\\,\\% at step 500 and 4.9\\,\\% at the end", "s04_model", " 500      0.143     6.1%"),
    ("11.6 minutes of training", "s04_model", "trained in 11.6 min"),
    ("The blank is the likeliest symbol at 44.1\\,\\% of 9\\,762 frames", "s05_greedy", "44.1% of 9,762 frames"),
    ("\\emph{leli lo tesi ruri} for \\emph{lelilo tesiru ri}", "s05_greedy", "honi leli lo tesi ruri"),
    ("best path and a beam of 8 both give a WER of 31.6\\,\\%", "s09_beam", "beam 8               31.6%    4.6%"),
    ("to 32.8\\,\\% at weight 0.5 and 34.8\\,\\% at 1.0", "s09_beam", "beam 8, bigram 1.0   34.8%    4.8%"),
    ("On 200 sentences of 810 words, the WER is 31.6\\,\\% and the CER 4.6\\,\\%", "s06_edit_distance",
     "200 utterances, 810 words: WER 31.6%, CER 4.6%"),
    ("the WER would be 49.9\\,\\%", "s06_edit_distance", "WER 49.9%; sentences right 0, against 94"),
    ("Of 186 character edits, 27 remain", "s06_edit_distance", "character edits: 186; with the spaces removed from both sides: 27"),
    ("Of 4\\,028 spikes, 65.1\\,\\% are one output frame wide, 40\\,ms, and 34.3\\,\\% two", "s07_spikes",
     "4,028 spikes: 65.1% one frame (40 ms) wide, 34.3% two"),
    ("On the 336 words of sentences read right, the first letter's spike comes a median 75\\,ms", "s07_spikes",
     "336 words read right: first letter +75 ms"),
    ("the last letter's 22\\,ms before its end; 95.1\\,\\% of 1\\,457 letters", "s07_spikes", "95.1% of 1,457 letters"),
    ("the word starts are a median 83\\,ms off, 103\\,ms at the 90th percentile, and late by 53\\,ms", "s08_forced",
     "word start: 810 boundaries, median error 83 ms, 90th percentile 103 ms, mean signed +53 ms"),
    ("the word ends are a median 23\\,ms off, 46\\,ms at the 90th percentile, and early by 23\\,ms", "s08_forced",
     "word end: 810 boundaries, median error 23 ms, 90th percentile 46 ms, mean signed -23 ms"),
    ("27 of 2\\,000 utterances are too short, all of speaker S4", "s10_too_short",
     "27 of 2000 utterances too short, speakers ['S4']"),
    ("all 607\\,251 gradients are \\texttt{nan}", "s10_too_short", "mean inf; nan gradients 607,251"),
    ("the loss is 0, the mean 53.80", "s10_too_short", "mean 53.80; nan gradients 0"),
    ("Six words of the 200 sentences have a double letter", "s11_no_blank_repeat", "double letter in the references: 6"),
    ("Merging first, the WER is 15.4\\,\\%; dropping the blanks first, 15.7\\,\\%", "s11_no_blank_repeat",
     "drop blanks, then merge: WER 15.7%"),
    ("the held-out S6 has 42.7\\,\\%, from 34.2 to 51.6\\,\\%, and the highest CER, 6.9\\,\\%", "s12_speakers",
     "S6        185 Hz   42.7%    34.2 to  51.6%     6.9%  held out"),
    ("only S3's and S4's lie wholly below its point value", "s12_speakers", "S4        230 Hz   33.8%    25.1 to  42.6%"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_charts():
    rows = list(csv.DictReader(open(FIG / "forced.csv", encoding="utf8")))
    counts = {int(r["ms"]): int(r["count"]) for r in rows}
    assert counts[-90] == 136 and sum(counts.values()) == 810 and "In 136 of the 200 sentences" in TEX
    assert sum(c for m, c in counts.items() if -40 < m < 40) == 0 and "No word start is within 40\\,ms" in TEX
    wer = {r["speaker"]: float(r["wer"]) for r in csv.DictReader(open(FIG / "speakers.csv", encoding="utf8"))}
    assert max(wer, key=wer.get) == "S6" and wer["S6"] == 42.7
    spikes = list(csv.DictReader(open(FIG / "spikes.csv", encoding="utf8")))
    assert spikes[0]["time"] == "0.015" and spikes[0]["label"] == "n"
