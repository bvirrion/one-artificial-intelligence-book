"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
import struct
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "23-autoencoders-and-representations"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("with a mean squared error of 0.0025 per pixel", "s07_overcomplete", "code of 784, linear       0.00247"),
    ("six and a half times worse, 0.0162", "s07_overcomplete", "code of 32                0.01618"),
    ("the wide code scores 78.8\\,\\%, exactly what the raw pixels score", "s08_probe",
     "overcomplete (784)             0.711            0.788"),
    ("78.8", "s08_probe", "pixels (784)                   0.709            0.789"),
    ("The 32 numbers score 78.0\\,\\%", "s08_probe", "autoencoder (32)               0.681            0.780"),
    ("An error of 0.0162 per pixel on test images, against 0.0866 for the mean image", "s01_autoencoder",
     "reconstruction error: train 0.0161, test 0.0162"),
    ("0.0866", "s01_autoencoder", "the mean training image, for every test image: 0.0866"),
    ("60.3\\,\\% of the targets are below 0 and 25.1\\,\\% above 1", "s02_standardise",
     "test values below 0: 60.3%, above 1: 25.1%"),
    ("The error, 0.5014, cannot go below 0.4385", "s02_standardise",
     "reconstruction error, standardised units: 0.5014"),
    ("0.4385", "s02_standardise", "the best that any output in [0, 1] can do: 0.4385"),
    ("$-0.286/0.353 = -0.809$", "s02_standardise", "pixels standardised with mean 0.286 and spread 0.353"),
    ("its error is 0.1066", "s03_scale", "standardised, linear output     : 0.1066"),
    ("$0.1066 \\times 0.353^2 = 0.0133$", "s03_scale", "the same, in pixel units        : 0.0133"),
    ("39\\,\\% above it after five epochs and 1.7\\,\\% above it after twenty", "s04_pca",
     "linear autoencoder,  5 epochs: train 0.02113"),
    ("1.7\\,\\%", "s04_pca", "linear autoencoder, 20 epochs: train 0.01543"),
    ("The PCA rebuild sits on the floor", "s04_pca", "PCA rebuild, train: 0.01517"),
    ("25 of the 32 cosines are above 0.99", "s05_angles", "cosines above 0.99: 25 of 32"),
    ("no decoder column is closer than 0.611", "s05_angles", "largest 0.611"),
    ("the smallest is 0.250", "s05_angles", "smallest 0.250"),
    ("with a median best match of 0.387", "s05_angles", "median 0.387"),
    ("at two numbers the non-linear code rebuilds with 0.0319 against PCA's 0.0461, and classifies 56.2\\,\\% against"
     " 50.2\\,\\%", "s06_sweep", "    2       0.0461        0.0319        0.502         0.562"),
    ("0.0165 down to 0.0155 at 128, while PCA's keeps falling, to 0.0064", "s06_sweep",
     "  128       0.0064        0.0155        0.789         0.787"),
    ("0.0165", "s06_sweep", "   16       0.0205        0.0165        0.769         0.768"),
    ("within 0.042 of the identity", "s07_overcomplete",
     "distance from the identity, first 32 principal directions: 0.042"),
    ("0.926", "s07_overcomplete", "distance from the identity, last 384 principal directions: 0.926"),
    ("comes back with 0.0512", "s07_overcomplete", "code of 784, linear       0.00247        0.05124"),
    ("76.1 and 76.5\\,\\% against 75.1\\,\\%", "s08_probe", "PCA (32)                       0.704            0.782        0.765"),
    ("75.1", "s08_probe", "pixels (784)                   0.709            0.789        0.751"),
    ("the identity, at 0.0000", "s09_denoise", "do nothing: 0.0000"),
    ("the denoiser's error is 0.0200, for each of three seeds, against 0.0658 to 0.0706 for the plain autoencoder and"
     " 0.1033", "s10_clean", "  0   0.0706     0.0200       0.1033           0.780       0.784          0.0162"),
    ("78.4, 77.9 and 78.0\\,\\% against 78.0, 78.1 and 77.9\\,\\%", "s10_clean",
     "  1   0.0658     0.0200       0.1033           0.781       0.779          0.0158"),
    ("0.0158, probe at 78.1 and 77.9\\,\\%", "s10_clean",
     "  2   0.0667     0.0200       0.1033           0.779       0.780          0.0158"),
    ("0.0137 against 0.0162, with 111\\,521 parameters against 419\\,120", "s11_conv",
     "conv, kernel 3: 111521 parameters, error 0.0137, pattern 1.017"),
    ("both kernels give 1.02, the perceptron 1.01", "s11_conv", "conv, kernel 4: 115217 parameters, error 0.0134, pattern 1.018"),
    ("1.01", "s11_conv", "MLP, code 32  : 419120 parameters, error 0.0162, pattern 1.007"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert round(100 * (1 - 0.0162 / 0.0866)) == 81 and "remove 81\\,\\% of the error" in TEX
    assert round(0.01618 / 0.00247, 1) == 6.6  # "six and a half times"
    assert round(0.1066 / 0.0162, 1) == 6.6
    assert round(0.1066 * 0.353**2, 4) == 0.0133 and round(-0.286 / 0.353, 3) == -0.81
    assert round(100 * (0.02113 / 0.01517 - 1)) == 39 and round(100 * (0.01543 / 0.01517 - 1), 1) == 1.7
    assert round((1 - 0.286) / 0.353, 2) == 2.02 and "become 2.02" in TEX
    assert round(111_521 / 419_120, 2) == 0.27  # "a quarter of the parameters"
    assert round(0.0706 / 0.0200, 1) == 3.5 and round(0.0658 / 0.0200, 1) == 3.3 and round(0.1033 / 0.0200, 1) == 5.2
    assert round(784 / 32, 1) == 24.5 and "25 times smaller" in TEX


def test_the_sweep_csv_is_the_printed_table():
    rows = [line.split() for line in out("s06_sweep").splitlines()[2:]]
    with (FIG / "sweep.csv").open(encoding="utf8") as f:
        table = [[row["k"], row["pca_error"], row["ae_error"], row["pca_probe"], row["ae_probe"]]
                 for row in csv.DictReader(f)]
    assert table == rows and len(rows) == 7


def png_size(path):
    with path.open("rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def test_the_grids_hold_four_items_and_their_rows():
    tile = 28 * 4 + 2
    assert png_size(FIG / "rebuilds.png") == (4 * tile - 2, 5 * tile - 2)
    assert png_size(FIG / "denoising.png") == (4 * tile - 2, 4 * tile - 2)
    assert TEX.count("Copyright (c) 2017 Zalando SE, MIT licence, not covered by this book's licence") == 2
