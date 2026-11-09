# 26. Gaussian Processes --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Sixty years of a generated monthly series built to look like a long atmospheric record (no real readings are used: data ruling of 2026-11-05). An RBF that only says nearby months are similar forecasts the training mean by the end of the hidden decade, 60 below the truth. Say in the kernel that there is a trend that may bend and a yearly cycle, and the forecast misses by 0.41. The data and the code are the same. A kernel is a belief.
- **Sections.** Functions as a distribution; Conditioning on data; Length-scales and the evidence; Kernels as beliefs; A long record; The cubic cost.
- **Defines.** Gaussian process; length-scale; Matérn kernel; periodic kernel; inducing points.
- **Uses (defined elsewhere).** Book 1 ch. 18: conditional distribution of a Gaussian, Cholesky factor; ch. 11: kernel, Gram matrix, RBF kernel; ch. 21: evidence; ch. 24: posterior predictive distribution, aleatoric and epistemic uncertainty; Book 7 ch. 12: BLAS, recalled in a clause for the timing; forward pointer: neural tangent kernel (Book 3 ch. 29).
- **Listing arc.** As written (16 steps): s01 new file, RBF on 25 inputs, draw five functions; s02 200 inputs, Cholesky fails (crashes); s03 jitter sweep; s04 <- s01 add exact conditioning; s05 <- s04 add noise, twelve generated noisy points of sin x; s06 linear kernel equals ch. 24's Bayesian line on ch. 24's five points; s07 length-scale 0.1/1/10 (wrong); s08 log evidence, seven points from a GP, grid peaks, L-BFGS from two starts (wrong: local optimum); s09 Matérn 3/2, periodic, sum, product; s10 generated record, RBF held at one year and fully fitted; s11 composite with an RBF trend (wrong: cannot bend); s12 quadratic trend, the fix (planted, and said so); s13 explicit inverse against Cholesky (wrong); s14 Cholesky time 500 to 8000, MEASURED; s15 4000 points, subset against inducing points, MEASURED; s16 scikit-learn agrees at fixed hyperparameters.
- **Staged failures.** crashes: Cholesky fails with LinAlgError on a fine grid: the Gram matrix is numerically not positive definite; wrong: length-scale too short: mean returns to prior between points, with a band that looks careful; wrong: evidence optimum at a poor local optimum (or all noise); a confident flat line; wrong: the explicit inverse: quietly loses digits, and variances go negative
- **Figures.** prior draws for four kernels; posterior band for three length-scales; generated-record forecasts for three models, hidden decade shaded; time against n, log-log, slope-3 reference line drawn from the captured output
- **Lab components.** none
- **Data.** All generated and seeded, said so in the text: the 60-year record (quadratic trend, two-harmonic season with growing amplitude, AR(1) wiggles, noise 0.2), sin x samples, GP draws. No NOAA or other download.
- **Weekend problem.** The cubic wall. Named result: from measured Cholesky times, the n at which one exact fit takes an hour on this machine, and the same with 100 evidence evaluations; the inducing-point count giving the same error at a hundredth of the cost, if one exists.
- **Facts to verify.** Rasmussen and Williams 2006, chapters 4 and 5 (Matérn, periodic kernel, local optima of the evidence, the CO2 example's numbers); Titsias 2009; scikit-learn 1.7 GaussianProcessRegressor defaults. NOAA data facts dropped with the data.

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Rasmussen and Williams, Gaussian Processes for Machine Learning, MIT Press 2006, chapter 5. Section 5.4.1: the marginal likelihood can have several local optima, each an interpretation of the data; Figure 5.5, seven points from a GP with (l, sf^2, sn^2) = (1, 1, 0.1), two optima (short length-scale with little noise, long with much noise). Section 5.4.3: the Mauna Loa CO2 record, 545 monthly values 1958 to 2003; sum of four kernels (SE trend, periodic times SE, rational quadratic, SE plus white noise), 11 hyperparameters; log marginal likelihood -108.5; trend length-scale 67 years; seasonal decay 90 years; forecast 20 years ahead | authors' site, free with the publisher's agreement | https://gaussianprocess.org/gpml/chapters/RW5.pdf | 2026-11-06 | PDF read (sections 5.4.1, 5.4.3) | Length-scales and the evidence; s08 failure; A long record; omsources |
| F2 | Rasmussen and Williams 2006, chapter 4: Matérn nu = 3/2 is (1 + sqrt(3) r / l) exp(-sqrt(3) r / l), eq. 4.17; the process is k times mean-square differentiable iff nu > k; nu = 3/2 and 5/2 the most interesting for machine learning; the periodic kernel exp(-2 sin^2((x - x')/2) / l^2), eq. 4.31, from mapping x to a circle (MacKay) | authors' site | https://gaussianprocess.org/gpml/chapters/RW4.pdf | 2026-11-06 | PDF read (sections 4.2.1, 4.2.3) | Kernels as beliefs; definitions of the Matérn and periodic kernels |
| F3 | Titsias, Variational learning of inducing variables in sparse Gaussian processes, AISTATS 2009, PMLR 5:567-574: inducing inputs as variational parameters, chosen by minimising a KL divergence, jointly with the hyperparameters by maximising a lower bound; the bound log N(y \| 0, s^2 I + Q_nn) - Tr(K_nn - Q_nn) / (2 s^2), eq. 9; cost O(n m^2) against O(n^3) | PMLR proceedings | https://proceedings.mlr.press/v5/titsias09a.html | 2026-11-06 | abstract page and PDF read (sections 1 to 3) | The cubic cost; exercise 8; omsources; iq 6 |
| F4 | scikit-learn 1.7 GaussianProcessRegressor: with kernel None the default is ConstantKernel(1.0, constant_value_bounds="fixed") * RBF(1.0, length_scale_bounds="fixed"); alpha, default 1e-10, added to the diagonal of the kernel matrix, interpretable as noise variance; optimizer None keeps the kernel's parameters fixed; normalize_y False by default | scikit-learn documentation | https://scikit-learn.org/1.7/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html | 2026-11-06 | page read | dat:cml:gaussian-processes:sklearn; s16 |

## EXCLUDED

- NOAA GML Mauna Loa monthly CO2 data, its use statement and the Keeling record's start year: the data are not downloaded (data ruling), so the chapter uses a generated record and states only what Rasmussen and Williams report about the real one.
- The brief's Phase A probe (Cholesky about 0.13 s at n = 2000 and 1.1 s at n = 4000): superseded by s14's captured times (0.224 s and 1.066 s), measured under a load average of about 5 from other agents.
- Hensman-style stochastic variational GPs and structured (Toeplitz, Kronecker) solvers beyond a one-line mention of the Toeplitz structure: not sourced, not taught.

## What the steps changed

- s01 first used 200 inputs as the brief said: the Cholesky factorisation already fails at about 40 points on [0, 10] with length-scale 1, so s01 draws on 25 points and the 200-point grid became s02's crash.
- s03 first compared draws with and without jitter, which showed nothing; it now reports how well L L^T reproduces K and the noise the jitter adds.
- s10 first used scikit-learn's default-like RBF with noise 1e-5: the extrapolation swung wildly. The weak model is now an RBF with its length-scale held at one year and scale and noise fitted, which reverts to the training mean as the hook says.
- The brief's composite (RBF trend) covers only 42 percent of the hidden decade: kept as the failure s11, with the quadratic-trend kernel s12 as the fix; the text says the quadratic was planted.
- s08's first seed showed a single optimum; seed 13 shows three grid peaks, and bounds keep L-BFGS where K is finite.
- s14 up to n = 4000 gave a slope near 2; n = 8000 was added and the last doubling (2.74) is reported beside the overall slope (2.29).
- s06's comment first called its points a fresh draw; they are ch. 24's five points (same seed and line), which the text now says.
- The weekend script gained the laptop's speed, the two-matrix memory wall and the m = 100 reach; Titsias's exercise reports the trace term as well.
