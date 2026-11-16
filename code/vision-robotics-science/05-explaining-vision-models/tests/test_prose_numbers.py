"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("50\\,186 weights, 938 steps of 64 images; test accuracy 0.871", "s01_train", "50,186 weights, 938 steps of 64 images test accuracy on 2000 images: 0.871"),
    ("predicted as one with probability 0.839", "s01_train", "predicted Ankle boot, probability 0.839"),
    ("The largest gradient, 0.865, is at row 22, column 17", "s02_gradient", "largest 0.865, at (22, 17)"),
    ("0.649 for the gradient, 0.800 for the gradient times the input", "s03_noise", "gradient: rank correlation with a nearby input's map 0.649"),
    ("0.649 for the gradient, 0.800 for the gradient times the input", "s03_noise", "grad x input: rank correlation with a nearby input's map 0.800"),
    ("SmoothGrad: 0.969", "s04_smoothgrad", "SmoothGrad: rank correlation with a nearby input's map 0.969"),
    ("mean 6.53, smallest 1.56", "s05_integrated", "mean 6.53, smallest 1.56"),
    ("41\\,\\% with 5 steps, 12\\,\\% with 20, 6.2\\,\\% with 50", "s05_integrated", "5 steps: sum of the map against the logit change, largest error 40.99%"),
    ("41\\,\\% with 5 steps, 12\\,\\% with 20, 6.2\\,\\% with 50", "s05_integrated", "20 steps: sum of the map against the logit change, largest error 12.13%"),
    ("41\\,\\% with 5 steps, 12\\,\\% with 20, 6.2\\,\\% with 50", "s05_integrated", "50 steps: sum of the map against the logit change, largest error 6.20%"),
    ("Half the pixels (51\\,\\%) are background", "s06_baselines", "background: 51% of the pixels"),
    ("0.000 from black, 0.430 from the blurred copy, 0.614 from noise", "s06_baselines", "black: share on the background 0.000, rank correlation with black 1.000"),
    ("rank correlation with the map from black 0.185 and $-0.103$", "s06_baselines", "blurred: share on the background 0.430, rank correlation with black 0.185"),
    ("rank correlation with the map from black 0.185 and $-0.103$", "s06_baselines", "noise: share on the background 0.614, rank correlation with black -0.103"),
    ("rank correlation with the gradient map 0.041 over 100 images", "s07_occlusion_cam", "occlusion (rank correlation with the gradient map 0.041)"),
    ("rank correlation 0.052 over the 57 images whose map is not empty", "s07_occlusion_cam", "Grad-CAM (rank correlation with the gradient map 0.052 (43 empty)): image 0: every value of the map is 0"),
    ("Random order: 0.872 down to 0.543", "s08_deletion", "random: 0.872 0.863 0.840 0.806 0.727 0.543"),
    ("Gradient 0.414, SmoothGrad 0.388, Grad-CAM 0.447", "s08_deletion", "gradient: 0.872 0.838 0.806 0.743 0.627 0.414"),
    ("Gradient 0.414, SmoothGrad 0.388, Grad-CAM 0.447", "s08_deletion", "SmoothGrad: 0.872 0.845 0.808 0.765 0.655 0.388"),
    ("Gradient 0.414, SmoothGrad 0.388, Grad-CAM 0.447", "s08_deletion", "Grad-CAM: 0.872 0.853 0.809 0.775 0.598 0.447"),
    ("gradient times input 0.123, integrated gradients 0.110, occlusion 0.176 (and 0.649 after only 2\\,\\%)", "s08_deletion",
     "occlusion: 0.872 0.649 0.445 0.348 0.249 0.176"),
    ("gradient times input and integrated gradients leave 0.498 and 0.463 against 0.806", "s08_deletion", "grad x input: 0.872 0.789 0.638 0.498 0.271 0.123"),
    ("gradient times input and integrated gradients leave 0.498 and 0.463 against 0.806", "s08_deletion", "integrated: 0.872 0.767 0.611 0.463 0.223 0.110"),
    ("gradient 0.133, 0.063, 0.046; SmoothGrad 0.136, 0.109, 0.062", "s09_cascade", "gradient: 1.000 0.133 0.063 0.046"),
    ("gradient 0.133, 0.063, 0.046; SmoothGrad 0.136, 0.109, 0.062", "s09_cascade", "SmoothGrad: 1.000 0.136 0.109 0.062"),
    ("gradient times input 0.880, 0.868, 0.870; integrated gradients 0.879, 0.866, 0.870", "s09_cascade", "grad x input: 1.000 0.880 0.868 0.870"),
    ("gradient times input 0.880, 0.868, 0.870; integrated gradients 0.879, 0.866, 0.870", "s09_cascade", "integrated: 1.000 0.879 0.866 0.870"),
    ("occlusion 0.726, 0.723, 0.683. Grad-CAM is empty for 43 to 52 maps of 100", "s09_cascade", "occlusion: 1.000 0.726 0.723 0.683"),
    ("occlusion 0.726, 0.723, 0.683. Grad-CAM is empty for 43 to 52 maps of 100", "s09_cascade",
     "Grad-CAM: 1.000 (43 empty) -0.152 (43 empty) -0.144 (52 empty) 0.128 (43 empty)"),
    ("training accuracy 0.949, test accuracy 0.098", "s10_labels", "shuffled labels: training accuracy 0.949, test accuracy 0.098"),
    ("gradient 0.118, SmoothGrad 0.090, gradient times input 0.876, integrated gradients 0.878, occlusion 0.732; Grad-CAM $-0.007$ (49 maps empty)",
     "s10_labels", "gradient: rank correlation with the trained model's maps 0.118 grad x input: rank correlation with the trained model's maps 0.876"
     " SmoothGrad: rank correlation with the trained model's maps 0.090 integrated: rank correlation with the trained model's maps 0.878"
     " Grad-CAM: rank correlation with the trained model's maps -0.007 (49 empty) occlusion: rank correlation with the trained model's maps 0.732"),
    ("gradient 0.144 and 0.079; gradient times input 0.350 and 0.322; SmoothGrad 0.137 and 0.142; integrated gradients 0.356 and 0.325; occlusion 0.389 and 0.393; Grad-CAM 0.024 (43 empty) and 0.061",
     "s11_edges", "gradient: rank correlation with the edges: trained 0.144, random 0.079 grad x input: rank correlation with the edges: trained 0.350, random 0.322"
     " SmoothGrad: rank correlation with the edges: trained 0.137, random 0.142 integrated: rank correlation with the edges: trained 0.356, random 0.325"
     " Grad-CAM: rank correlation with the edges: trained 0.024 (43 empty), random 0.061 occlusion: rank correlation with the edges: trained 0.389, random 0.393"),
    ("Marked test shirts: accuracy 1.000; unmarked: 0.000; other items with the mark: called a shirt 0.627", "s12_shortcut",
     "shirts with the mark: accuracy 1.000 shirts without it: accuracy 0.000 other items, marked: called a shirt 0.627"),
    ("gradient 0.159, SmoothGrad 0.167, gradient times input 0.525, integrated gradients 0.515, occlusion 0.071", "s12_shortcut",
     "gradient: share on the mark 0.159 (2 of 784 pixels: 0.003) grad x input: share on the mark 0.525 (2 of 784 pixels: 0.003)"
     " SmoothGrad: share on the mark 0.167 (2 of 784 pixels: 0.003) integrated: share on the mark 0.515 (2 of 784 pixels: 0.003)"
     " Grad-CAM: share on the mark none, every map is empty (2 of 784 pixels: 0.003) occlusion: share on the mark 0.071"),
    ("shirt probability 0.998 down to 0.001, every decision changed", "s13_intervene", "mark removed: shirt probability 0.998 -> 0.001; decisions changed 1.00"),
    ("0.001 for the four gradient-based maps, 0.223 for occlusion; Grad-CAM ranks nothing", "s13_intervene",
     "gradient: its top 2 pixels removed: shirt probability 0.001 (100 maps) grad x input: its top 2 pixels removed: shirt probability 0.001 (100 maps)"
     " SmoothGrad: its top 2 pixels removed: shirt probability 0.001 (100 maps) integrated: its top 2 pixels removed: shirt probability 0.001 (100 maps)"
     " Grad-CAM: its top 2 pixels removed: shirt probability none, every map is empty occlusion: its top 2 pixels removed: shirt probability 0.223 (100 maps)"),
]


def output(name):
    return " ".join((OUT / f"{name}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_and_derived_numbers():
    cascade = {int(r["layers"]): r for r in table("cascade.csv")}
    assert cascade[3]["integrated"] == "0.870" and cascade[1]["gradient"] == "0.133"
    assert max(abs(float(cascade[k]["gradxinput"]) - float(cascade[k]["integrated"])) for k in range(4)) <= 0.002 + 1e-9
    assert "follows integrated gradients within 0.002" in TEX
    deletion = {r["share"]: r for r in table("deletion.csv")}
    assert deletion["0.4"]["random"] == "0.543" and deletion["0.02"]["occlusion"] == "0.649"
    assert "its rank correlation with the trained model's map is 0.87" in TEX
    assert round(0.159 / (2 / 784)) == 62 and round(0.525 / (2 / 784)) == 206
    assert "16 to 53\\,\\% of their attribution on 2 of 784 pixels" in TEX
    assert 100 - 43 == 57
