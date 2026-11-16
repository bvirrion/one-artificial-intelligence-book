"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/10-neural-vocoders.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/10-neural-vocoders"

CLAIMS = [
    ("Each layer doubles the field: 1\\,024 samples, 64\\,ms, after 10 layers", "s01_receptive",
     "1024 samples = 64 ms at 16000 Hz"),
    ("where undilated layers of width 2 would need 1\\,023", "s01_receptive", "same field: 1023"),
    ("Three such stacks see 3\\,070 samples, 192\\,ms", "s01_receptive", "3070 samples, 192 ms"),
    ("a change at sample 2\\,000 moves outputs 2\\,000 to 2\\,999 only", "s02_causal_check",
     "moves outputs 2000 to 2999"),
    ("it reaches back to output 1\\,488", "s02_causal_check", "moves outputs 1488 to 2511"),
    ("mu-law gives 37.7\\,dB of SNR against 33.7 for plain 8 bits", "s03_mulaw",
     "-20.0 dBFS           33.7 dB            37.7 dB"),
    ("at $-40$\\,dBFS 35.6 against 13.7", "s03_mulaw", "-40.0 dBFS           13.7 dB            35.6 dB"),
    ("at $-60$\\,dBFS 23.7 against 0.1", "s03_mulaw", "-60.0 dBFS            0.1 dB            23.7 dB"),
    ("128\\,512 parameters and a field of 1\\,024 samples", "s04_tiny_wavenet", "128,512 parameters; field 1024"),
    ("The cross-entropy starts at 5.585 nats", "s04_tiny_wavenet", "step     1: cross-entropy 5.585"),
    ("a uniform guess over 256 classes, 5.545", "s04_tiny_wavenet", "uniform over 256 classes: 5.545"),
    ("falls to 2.222 after 2\\,000 steps", "s04_tiny_wavenet", "step  2000: cross-entropy 2.222"),
    ("2.857 at step 500, 2.515 at step 1\\,000", "s04_tiny_wavenet", "step   500: cross-entropy 2.857"),
    ("2.857 at step 500, 2.515 at step 1\\,000", "s04_tiny_wavenet", "step  1000: cross-entropy 2.515"),
    ("22\\,264 samples take 21.7\\,s, 974\\,$\\mu$s a sample, 15.6 times slower", "s05_ar_cost",
     "22264 samples in 21.7 s: 974 us a sample, real-time factor 15.6"),
    ("the same top class for 100.0\\,\\% of them", "s05_ar_cost", "same top class for 100.0%"),
    ("The spectral convergence is 0.574 and the log-mel error 2.70 nats", "s05_ar_cost",
     "spectral convergence 0.574; log-mel error 2.70 nats"),
    ("65\\,185 parameters turn 100 frames into 16\\,000 samples", "s06_upsampler",
     "65,185 parameters; 100 frames in, 16000 samples out"),
    ("from 0.0717 to 0.0665", "s06_upsampler", "step  500: L1 0.0717"),
    ("from 0.0717 to 0.0665", "s06_upsampler", "step 3000: L1 0.0665"),
    ("the log-mel frames are 3.06 nats off", "s06_upsampler",
     "spectral convergence 0.900; log-mel error 3.06 nats; above 4 kHz -29.2 dB"),
    ("Spectral convergence falls from 0.779 at step 500 to 0.540 at 3\\,000", "s07_stft_loss",
     "step  500: STFT loss 1.346, spectral convergence 0.779"),
    ("Spectral convergence falls from 0.779 at step 500 to 0.540 at 3\\,000", "s07_stft_loss",
     "step 3000: STFT loss 1.024, spectral convergence 0.540"),
    ("the STFT loss reaches 0.540, 1.49 nats and $-1.6$\\,dB", "s07_stft_loss",
     "floor 1e-3: spectral convergence 0.540, log-mel error 1.49, above 4 kHz -1.6 dB"),
    ("floored at $10^{-7}$, 0.662, 1.34 nats and $-2.8$\\,dB", "s07_stft_loss",
     "floor 1e-7: spectral convergence 0.662, log-mel error 1.34, above 4 kHz -2.8 dB"),
    ("On speech the two generators score the same, 0.540 and 0.541", "s08_checkerboard",
     "kernels 2 x stride: spectral convergence 0.540; from silence -52.1 dBFS"),
    ("On speech the two generators score the same, 0.540 and 0.541", "s08_checkerboard",
     "kernels 12, 7, 6: spectral convergence 0.541; from silence -42.5 dBFS"),
    ("Its four strongest lines are at 200, 300, 400 and 500\\,Hz", "s08_checkerboard",
     "strongest lines at 200, 300, 400, 500 Hz"),
    ("it ends at 0.516, against 0.529 for the STFT loss alone", "s09_discriminator",
     "2000                                 0.683                 0.516"),
    ("rises from 0.540 to 0.768 after 500 steps", "s09_discriminator",
     " 500                                 0.768                 0.556"),
    ("a spectral convergence of 0.683 against 0.529, a log-mel error of 1.85 nats against 1.37", "s09_discriminator",
     "STFT loss, 5,000 steps             0.529           1.37      -1.3 dB          25.0 dB"),
    ("a spectral convergence of 0.683 against 0.529, a log-mel error of 1.85 nats against 1.37", "s09_discriminator",
     "GAN, weights 1 and 2               0.683           1.85      -0.7 dB          24.5 dB"),
    ("with a log-mel error of 1.46, a little worse", "s09_discriminator",
     "GAN, weights 0.1 and 0.2           0.516           1.46      -1.5 dB          24.9 dB"),
    ("their spread is 24.5 to 25.0\\,dB against 31.0", "s09_discriminator", "31.0 dB"),
    ("the spectral convergence jumps to 1.505 at step 200 and 2.369 at step 500", "s10_d_wins",
     "step  200: generator  4.946, discriminators 2.465, spectral convergence 1.505"),
    ("the spectral convergence jumps to 1.505 at step 200 and 2.369 at step 500", "s10_d_wins",
     "step  500: generator 12.587, discriminators 1.252, spectral convergence 2.369"),
    ("the discriminators' loss falls from 2.46 to 0.89 at step 700", "s10_d_wins",
     "step  700: generator  5.761, discriminators 0.891"),
    ("the discriminators' loss falls from 2.46 to 0.89 at step 700", "s10_d_wins",
     "step  100: generator  2.337, discriminators 2.463"),
    ("and is 0.871 after 1\\,000 steps", "s10_d_wins", "after 1,000 steps: spectral convergence 0.871"),
    ("at the original's level, $-0.1$\\,dB", "s10_d_wins", "above 4 kHz -0.1 dB"),
    ("Griffin--Lim: 0.305, 0.21 nats, 69.6\\,\\% of vowel frames, a real-time factor of 0.2128", "s11_compare",
     "Griffin-Lim, 100               0.305            0.21          69.6%             0.2128"),
    ("WaveNet: 0.634, 2.40, 23.1\\,\\%, 12.2122", "s11_compare",
     "WaveNet                        0.634            2.40          23.1%            12.2122"),
    ("The STFT-loss generator: 0.533, 1.47, 74.8\\,\\%, 0.0042", "s11_compare",
     "STFT-loss generator            0.533            1.47          74.8%             0.0042"),
    ("The GAN vocoder: 0.506, 1.45, 76.5\\,\\%, 0.0043", "s11_compare",
     "GAN vocoder                    0.506            1.45          76.5%             0.0043"),
    ("The originals: 73.2\\,\\% of 1\\,276 vowel frames", "s11_compare", "vowels right 73.2% of 1276 frames"),
    ("On S6 the spectral convergence is 0.498, the log-mel error 1.51 nats and the high band 1.6\\,dB short",
     "s12_unseen_speaker", "S6        185 Hz                 0.498            1.51        -1.6 dB  held out"),
    ("0.456 to 0.519, 1.48 to 1.67 and $-2.2$ to $-1.3$\\,dB", "s12_unseen_speaker",
     "S3        205 Hz                 0.456            1.48        -1.5 dB"),
    ("0.456 to 0.519, 1.48 to 1.67 and $-2.2$ to $-1.3$\\,dB", "s12_unseen_speaker",
     "S4        230 Hz                 0.519            1.51        -1.3 dB"),
    ("0.456 to 0.519, 1.48 to 1.67 and $-2.2$ to $-1.3$\\,dB", "s12_unseen_speaker",
     "S2        135 Hz                 0.497            1.67        -2.2 dB"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_ratios_in_the_prose():
    out = (OUT / "s11_compare.txt").read_text(encoding="utf8")
    rtf = {name: float(row.split()[-1]) for row in out.splitlines()
           for name in ("Griffin-Lim, 100", "WaveNet", "STFT-loss generator", "GAN vocoder") if row.startswith(name)}
    assert round(rtf["Griffin-Lim, 100"] / rtf["GAN vocoder"], -1) == 50 and "about 50 times more" in TEX
    assert round(rtf["WaveNet"] / rtf["STFT-loss generator"], -2) == 2900
    assert "about 2\\,900 times the generators' time" in TEX
    assert round(-42.5 - -52.1, 1) == 9.6 and "9.6\\,dB louder" in TEX
    s12 = (OUT / "s12_unseen_speaker.txt").read_text(encoding="utf8")
    worse = [row for row in s12.splitlines()[2:8] if float(row.split()[3]) > 0.498]
    assert len(worse) == 3 and "better than three of them on spectral convergence" in TEX


def test_charts():
    rows = list(csv.DictReader(open(FIG / "losses.csv", encoding="utf8")))
    at = {int(r["step"]): r for r in rows}
    assert at[3000]["l1"] == "0.9000" and at[3000]["stft"] == "0.5396" and at[5000]["stft"] == "0.5285"
    assert at[3500]["gan"] == "0.7684" and at[5000]["gan_light"] == "0.5157"
    assert "jumps to 0.768 by step 3\\,500 and stays near 0.68" in TEX and "it ends at 0.516" in TEX
    rtf = {r["vocoder"]: r["rtf"] for r in csv.DictReader(open(FIG / "rtf.csv", encoding="utf8"))}
    assert rtf == {"Griffin-Lim 100": "0.2128", "WaveNet": "12.2122", "STFT-loss generator": "0.0042",
                   "GAN vocoder": "0.0043"}
    for name in ("target", "wavenet", "stft", "gan"):
        assert (FIG / f"spec_{name}.png").exists()
