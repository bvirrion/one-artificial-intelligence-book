"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/03-spacetime-patches.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("every row holds the same 49\\,152 numbers", "s01_tubelets", "49,152 numbers"),
    ("the clip is 1\\,024 tokens", "s01_tubelets", "(1, 4, 4)    1024"),
    ("it is 64 tokens of 768 numbers", "s01_tubelets", "(4, 8, 8)      64                768"),
    ("folds the whole clip's time into 16 tokens", "s01_tubelets", "(16, 8, 8)      16"),
    ("$96 \\cdot 64 + 64 = 6\\,208$ parameters", "s02_embed", "parameters: 6208"),
    ("The two agree to $10^{-6}$", "s02_embed", "= 9.5e-07"),
    ("miss a straight path by 1.15 pixels at the median", "s03_transformer", "narrow: track error quartiles  0.94  1.15"),
    ("not one frame of the 512 is a clean square", "s03_transformer", "1.38 px;   0% square frames"),
    ("the training loss ended at 0.540", "s03_transformer", "training loss at the end 0.540"),
    ("The losses, 0.119 joint and 0.129 factorised", "s04_joint_vs_factorised", "training loss at the end 0.119"),
    ("The losses, 0.119 joint and 0.129 factorised", "s04_joint_vs_factorised", "training loss at the end 0.129"),
    ("the pixel model manages 0\\,\\% and 1.29", "s04_joint_vs_factorised", "joint: track error quartiles  1.01  1.29  1.61 px;   0%"),
    ("within 0.04 pixels at the median", "s04_joint_vs_factorised", "factorised: track error quartiles  1.07  1.25"),
    ("24 times fewer numbers than the clip", "s05_autoencoder", "256 numbers, 24 times fewer"),
    ("a root mean square error of 0.089", "s05_autoencoder", "root mean square error 0.089"),
    ("from 0.083 to 0.098", "s06_reconstruct", "0.098 0.088 0.087 0.090 0.083 0.084 0.088 0.092"),
    ("slightly worse, 0.098 and 0.092", "s06_reconstruct", "0.098 0.088 0.087 0.090 0.083 0.084 0.088 0.092"),
    ("0.15 pixels from a straight path at the median", "s06_reconstruct", "reconstruction: track error quartiles  0.12  0.15"),
    ("89\\,\\% of their frames are clean squares", "s06_reconstruct", "0.19 px;  89% square frames"),
    ("standard deviation of 1.63 and reaches $-9.6$", "s07_kl", "ae2: latent mean +0.55, std 1.63, range [-9.6, 7.6]"),
    ("its standard deviation 0.56", "s07_kl", "vae2: latent mean +0.01, std 0.56, range [-3.9, 4.9]"),
    ("0.113 against 0.089", "s07_kl", "reconstruction error 0.113"),
    ("61\\,\\% of the frames are clean squares and half the clips miss a straight path by less than 0.29 pixels",
     "s08_latent_diffusion", "latent_ae: track error quartiles  0.21  0.29  0.39 px;  61%"),
    ("The VAE's latent gives 46\\,\\%", "s08_latent_diffusion", "latent_vae: track error quartiles  0.39  0.56   inf px;  46%"),
    ("fails, at 5\\,\\%", "s08_latent_diffusion", "latent_x10: track error quartiles   inf   inf   inf px;   5%"),
    ("5\\,\\% of the frames are squares, and more than three quarters", "s08_latent_diffusion",
     "latent_x10: track error quartiles   inf   inf   inf"),
    ("more than a quarter of the clips have a frame where no square is found", "s08_latent_diffusion",
     "0.39  0.56   inf px"),
    ("its samples reach 61\\,\\%", "s08_latent_diffusion", "0.39 px;  61% square frames"),
    ("miss a straight path by 0.12 pixels at the median", "s09_time_halvings", "ae4: latent (2, 4, 4, 4)"),
    ("miss a straight path by 0.12 pixels at the median", "s09_time_halvings", "reconstruction: track error quartiles  0.10  0.12  0.14"),
    ("miss a straight path by 0.12 pixels at the median", "s09_time_halvings", "reconstruction: track error quartiles  0.10  0.12  0.16"),
    ("from 0.089 to 0.107 and 0.119", "s09_time_halvings", "root mean square error 0.107"),
    ("from 0.089 to 0.107 and 0.119", "s09_time_halvings", "root mean square error 0.119"),
    ("clean squares fall from 89\\,\\% to 75\\,\\%", "s09_time_halvings", "0.14 px;  75% square frames"),
    ("64, 32 and 16 tokens packed into one sequence of 112", "s10_packing", "[64, 32, 16] packed: (1, 112, 64)"),
    ("The mask allows 5\\,376 of the 12\\,544 pairs", "s10_packing", "mask: 5376 of 12544 pairs allowed"),
    ("by up to 0.20", "s11_pack_leak", "clip 2: max |packed - alone| = 0.20"),
    ("43\\,\\%, 71\\,\\% and 86\\,\\%", "s11_pack_leak", "attention on other clips 43%"),
    ("43\\,\\%, 71\\,\\% and 86\\,\\%", "s11_pack_leak", "attention on other clips 71%"),
    ("43\\,\\%, 71\\,\\% and 86\\,\\%", "s11_pack_leak", "attention on other clips 86%"),
    ("is 1\\,296\\,000 tokens", "s12_scale_down", "1,296,000      1.68e+12"),
    ("$1.7 \\times 10^{12}$ scores per head", "s12_scale_down", "1.68e+12"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_arithmetic_in_the_prose():
    assert 64 * 64 + 32 * 32 + 16 * 16 == 5376 and 112 ** 2 == 12_544
    assert [round(100 * k / 112) for k in (48, 80, 96)] == [43, 71, 86]
    assert 16 + 4 + 9 == 29 and 9 * 9 == 81  # the packing figure
    assert 8 * 16 * 16 // (4 * 4 * 4) == 32 and 8 * 3 * 16 * 16 // (4 * 4 * 4 * 4) == 24
    assert 2 * 4 * 4 * 3 == 96 and round(32 / 96, 4) == round(1 / 3, 4)
    assert (256 / 64) ** 2 == 16
    assert round(1_296_000 / 256) == 5062 and 25e6 < 1.68e12 / 6.55e4 < 26e6  # "5 000", "over 25 million"
    assert 1024 ** 2 == 1_048_576  # "a million scores"
    assert 16 / 4 * (32 / 8 / 2) ** 2 == 16  # the opening's latent cut


def test_times_in_the_prose():
    out = (OUT / "s04_joint_vs_factorised.txt").read_text(encoding="utf8")
    times = {}
    for frames in (8, 16, 32):
        line = next(x for x in out.splitlines() if x.lstrip().startswith(f"{frames} frames"))
        joint, fact = re.findall(r"(\d+\.\d+) s", line)
        times[frames] = (float(joint), float(fact))
    assert "joint attention takes 10.33 seconds, factorised 1.23" in TEX and times[32] == (10.33, 1.23)
    rj = (round(times[16][0] / times[8][0], 1), round(times[32][0] / times[16][0], 1))
    rf = (round(times[16][1] / times[8][1], 1), round(times[32][1] / times[16][1], 1))
    assert f"by a factor of {rj[0]} and from 16 to 32 by {rj[1]}" in TEX
    assert f"grows by {rf[0]} and then {rf[1]}" in TEX


def test_latent_times_in_the_prose():
    out = (OUT / "s08_latent_diffusion.txt").read_text(encoding="utf8")
    lat = [float(x) for x in re.findall(r"scale [\d.]+; 64 clips in (\d+\.\d+) s", out)]
    pix = float(re.search(r"^\s+64 clips in (\d+\.\d+) s", out, flags=re.M).group(1))
    assert len(lat) == 3 and all(round(t, 1) in (1.2, 1.3, 1.4, 1.5) for t in lat)
    assert "64 clips in about 1.3 seconds, decoding included; the pixel model takes 14." in TEX
    assert round(pix) == 14 and 9 < pix / max(lat) and pix / min(lat) < 12
    assert "falls by a factor of about 10, not 16" in TEX
