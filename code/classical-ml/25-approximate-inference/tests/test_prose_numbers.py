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
    ("$5.3 \\times 10^{-8}$ of it lies on the edge", "s01_grid", "mass at the edge 5.3e-08"),
    ("The posterior mean is $(0.603, 3.1)$, the standard deviations $(0.519, 0.947)$, the correlation 0.322",
     "s01_grid", "posterior mean [0.603 3.1  ], sd [0.519 0.947], correlation 0.322"),
    ("skewed, 0.396, and the log evidence is $-14.2539$", "s01_grid", "skewness of the slope 0.396; log evidence -14.2539"),
    ("The mode is $(0.549, 2.814)$ and the standard deviations $(0.499, 0.918)$. The log evidence is $-14.2796$",
     "s02_laplace", "mode [0.549 2.814], sd [0.499 0.918], log evidence -14.2796"),
    ("to $9.8 \\times 10^{-8}$", "s02_laplace", "Hessian against differences 9.8e-08"),
    ("accepted 37.6 percent of the time. The chain's mean $(0.595, 3.093)$ and standard deviations $(0.517, 0.935)$",
     "s03_metropolis", "chain mean [0.595 3.093], sd [0.517 0.935]"),
    ("slope mean of 3.947 and a standard deviation of 1.105. With it, 3.122 and 0.954", "s06_hastings",
     "without correction: mean [0.769 3.947], sd [0.577 1.105]"),
    ("slope mean of 3.947 and a standard deviation of 1.105. With it, 3.122 and 0.954", "s06_hastings",
     "with correction   : mean [0.62  3.122], sd [0.529 0.954]"),
    ("At 0.02, 97.4 percent of proposals are accepted and the slope's mean is 1.165", "s04_step_size",
     "step  0.02: acceptance 0.974, slope mean 1.165"),
    ("At 30, 0.3 percent are accepted, and the 1\\,800 states kept hold only 6 distinct slopes", "s04_step_size",
     "step 30.00: acceptance 0.003, slope mean 3.581, distinct values    6"),
    ("its slope at step 2\\,000 is 2.02", "s04_step_size", "0.88 0.66 2.02"),
    ("The stuck one's mean, 3.581", "s04_step_size", "slope mean 3.581"),
    ("step 0.2 is worth 129 independent draws, step 1 is worth 1\\,258, step 2.5 is worth 792, and step 6 is worth 201",
     "s05_ess", "step 2.5: acceptance 0.114, effective sample size of the slope    792"),
    ("Step 1, with acceptance 0.376", "s05_ess", "step 1.0: acceptance 0.376, effective sample size of the slope   1258"),
    ("The variances are 0.75, 0.19 and 0.0199", "s07_cavi", "variances [0.0199 0.0199]"),
    ("grow from 20 to 1\\,042", "s07_cavi", "after 1042 sweeps"),
    ("The variational mean is $(0.574, 3.084)$ and the standard deviations $(0.483, 0.862)$. The bound, $-14.3277$",
     "s08_vi", "VI  : mean [0.574 3.084], sd [0.483 0.862], ELBO -14.3277; 60 evaluations"),
    ("is 0.0738 below the log evidence, and the divergence summed on the grid is 0.0738", "s08_vi",
     "gap 0.0738; KL(q || posterior) on the grid 0.0738"),
    ("The spreads are 7 and 9 percent too narrow", "s08_vi", "sd ratio VI / grid [0.932 0.909]"),
    ("predicts $\\sqrt{1 - 0.322^2} = 0.947$", "s08_vi", "sqrt(1 - rho^2) for the grid's rho 0.947"),
    ("the weights' correlation becomes $-0.779$. The variational standard deviations shrink to 0.631 and 0.612",
     "s09_too_narrow", "x + 1: correlation -0.779; VI sd / true sd [0.631 0.612], sqrt(1 - rho^2) = 0.626"),
    ("hold 69 and 68 percent of the posterior. Laplace's hold 90 and 89 percent", "s09_too_narrow",
     "90% intervals hold: VI [0.692 0.684], Laplace [0.898 0.892]"),
    ("its gap grew from 0.074 to 0.500", "s09_too_narrow", "ELBO gap 0.500"),
    ("Seven starts reach $-3284.2$", "s13_cavi_mixture", "start 9: ELBO  -3284.2"),
    ("the others stop at $-3558.5$ and $-3726.2$", "s13_cavi_mixture", "start 6: ELBO  -3558.5"),
    ("predicts held-out points worse, $-3.6246$ against $-3.5535$", "s13_cavi_mixture",
     "start 3: ELBO  -3726.2, fell 0 times in 300 sweeps; held-out log predictive -3.5535"),
    ("at $-0.00$ and $0.75$", "s13_cavi_mixture", "worst start's means [-12.1   -8.01  -4.01  -0.     0.75   5.86  11.29]"),
    ("At $x = -3$ the grid gives 0.0025, Laplace 0.0074, VI 0.0038, the chain 0.0022, and the plugged-in mode 0.0004",
     "s11_far_point",
     "P(y = 1 | x = -3.0): grid 0.0025, Laplace 0.0074, VI 0.0038, chain 0.0022, MAP plugged in 0.0004"),
    ("Laplace: 20 evaluations, error 0.286 in the mean and 0.030 in the spread", "s12_costs",
     "Laplace                20         0.2859       0.0298"),
    ("VI: 2\\,400 evaluations, 0.029 and 0.086", "s12_costs", "VI                   2400         0.0287       0.0860"),
    ("errors in the mean 0.067, 0.012 and 0.0085, in the spread 0.074, 0.018 and 0.002", "s12_costs",
     "chain 200000       200000         0.0085       0.0017"),
    ("The bound is $-0.6931$, exactly $-\\log 2$", "s10_two_modes", "ELBO -0.6931 (log 2 = 0.6931)"),
    ("never leaves the right side", "s10_two_modes", "share on the right 1.000"),
    ("standard deviation 3.06", "s10_two_modes", "mean of the first coordinate 0, sd 3.06"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
