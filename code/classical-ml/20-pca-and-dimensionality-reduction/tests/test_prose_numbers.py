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
    ("The first component holds 14.9 percent of the variance; two hold 28.5 percent, ten 73.8 percent and thirty"
     " 95.9 percent", "s01_pca", "first 30 components keep 0.959"),
    ("The largest eigenvalue equals $s_1^2/(n - 1)$, 179.007", "s02_covariance",
     "largest eigenvalue 179.007, S[0]**2 / (n - 1) 179.007"),
    ("every $|\\cos|$ is 1", "s02_covariance", "[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]"),
    ("it falls from 3.66 to 0.88 grey levels", "s03_reconstruct", "88337.0                    88337.0            0.88"),
    ("Accuracy 0.618 with 2 components, 0.973 with 10, and 0.990 with 30, above the 0.983 of all 64 pixels",
     "s06_pca_knn", "        30  0.9899"),
    ("the first direction is the mean image, $|\\cos| = 0.99998$, and it claims 69.6 percent", "s04_no_centring",
     "its 'share of variance' 0.696"),
    ("Raw, the first component holds 99.8 percent of the variance and is proline alone, with weight $-1.000$",
     "s05_wine", "raw          first component: 0.998 of the variance; largest weights proline -1.000"),
    ("Standardised, it holds 36.2 percent and mixes flavanoids, total phenols", "s05_wine",
     "standardised first component: 0.362 of the variance; largest weights flavanoids -0.423, total_phenols"),
    ("Proline is measured in units whose standard deviation is 314; hue's is 0.228", "s05_wine",
     "standard deviation of proline 314.0; of hue 0.228"),
    ("then falls to 0.356; the nearest neighbour in the picture has the same digit for 98.7 percent", "s07_tsne",
     "final KL 0.3555; nearest neighbour in the picture has the same digit for 0.987"),
    ("The KL divergence rises during the first 100 steps", "s07_tsne", "iteration 100: KL(P || Q) 2.7324"),
    ("same digit for 98.8 percent of the points", "s08_sklearn_tsne", "same digit for 0.988 of the points"),
    ("98.2 to 98.8 percent", "s09_perplexity", "100  0.5940      0.982"),
    ("shrinks from 43.0 to 13.6", "s09_perplexity", "5  0.9444      0.988         43.0"),
    ("3.4 for the second", "s12_umap", "UMAP, seed 1: 3.4 s"),
    ("97.8 and 98.3 percent", "s12_umap", "same digit as nearest neighbour 0.983"),
    ("at 0.955", "s12_umap", "seed 0 against seed 1: 0.955"),
    ("Trustworthiness: PCA 0.830, t-SNE 0.993, UMAP 0.988. Rank correlation of distances: 0.585, 0.508 and 0.357",
     "s13_table", "UMAP                  0.988                    0.357"),
    ("Between random pairs the rank correlation is 0.508; between digit centres, 0.816", "s10_distances",
     "digit centres: 0.816"),
    ("1.54 in pixels and 4.19 in the picture", "s10_distances", "pixels 1.54, picture 4.19"),
    ("0.049 of the typical distance", "s11_noise", "distance / typical distance 0.049"),
    ("At perplexity 2 the picture packs neighbours three times closer, 0.017", "s11_noise",
     "perplexity  2: nearest-neighbour distance / typical distance 0.017"),
    ("picks 7 clusters with one seed and 10 with the other", "s14_cluster_the_picture",
     "t-SNE seed 1: k-means on the picture picks k = 10"),
    ("the same clusters score 0.010 and 0.001", "s14_cluster_the_picture", "in the original 10 columns 0.010"),
    ("agree at an ARI of 0.233", "s14_cluster_the_picture", "(ARI): 0.233"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_measured_captions_say_laptop():
    for step in ("s08_sklearn_tsne", "s12_umap", "s13_table"):
        assert "author's laptop" in (OUT / f"{step}.txt").read_text(encoding="utf8")
