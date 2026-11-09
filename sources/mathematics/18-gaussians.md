# 18. Gaussians --- brief and source ledger

## Brief

- **Kind.** lesson (16 pp)
- **Hook.** Draw a thousand points from a standard Gaussian in a thousand dimensions. The density peaks at the origin, yet the nearest point is about 30 away, and they are all about that far.
- **Sections.** One dimension; Sums and sampling; Two correlated variables; Covariance as a shape; Sampling with a Cholesky factor; Densities in many dimensions; Marginals and conditionals; Where the samples live.
- **Defines.** Gaussian distribution; standard normal distribution; covariance matrix; multivariate Gaussian; Cholesky factor; Mahalanobis distance; marginal distribution; conditional distribution.
- **Uses (defined elsewhere).** eigenvectors, positive definite (ch. 6); reparameterisation (Book 12 ch. 3, not defined); Gaussian processes (Book 2 ch. 26, which recalls the conditioning formula).
- **Listing arc.** s01 the density; a histogram against it; the area numerically; 68, 95, 99.7; s02 rng.normal(mu, sigma) takes a standard deviation: passing a variance runs, and the spread is wrong; s03 sums add means and variances; standardising; s04 Box--Muller from two uniforms, moments checked; s05 two independent coordinates: product density, circular contours; s06 correlation by construction: x2 = rho x1 + sqrt(1 - rho^2) z; the sample covariance; s07 eigenvectors of the covariance are the ellipse's axes (recall ch. 6); s08 sampling with a Cholesky factor: mu + L z; against multivariate_normal; s09 multiplying by the covariance instead of L: the shape looks right and the variances are squared; s10 a covariance that is not positive definite: LinAlgError; a tiny jitter and when it hides a real bug; s11 density at d = 1000 underflows to 0; the log density; solve rather than inv; s12 marginals: just drop coordinates, checked; s13 conditionals: the formula, checked by filtering samples in a thin slice; the mean is a line (recall ch. 5); s14 the shell: the norm concentrates near sqrt(d); pairs nearly orthogonal (recall ch. 2); s15 uncorrelated is not independent: x and s x with s a random sign, both Gaussian, zero covariance, plainly dependent; Laptop: instant; d = 1000 with 1000 samples needs 8 MB
- **Staged failures.** wrong: a variance passed as a standard deviation; wrong: the covariance used in place of its Cholesky factor; crashes: a non-positive-definite covariance; wrong: density underflow at high dimension; wrong: zero correlation read as independence
- **Figures.** chart: density and histogram; chart: 2-D samples and ellipses for three covariances; chart: conditional slice with the regression line; chart: histogram of the norm for d = 2, 10, 100, 1000
- **Data.** Synthetic.
- **Weekend problem.** Two noisy sensors. Named result: precision adds. Fusing two Gaussian measurements by the conditioning formula, by hand and by simulation, with the posterior variance quantified, and how correlated errors spoil the rule.
- **Facts to verify.** Box and Muller 1958 (Annals of Mathematical Statistics), for the attribution

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Box and Muller published the polar method of making two normal deviates from two uniforms in 1958 | G. E. P. Box and M. E. Muller, "A Note on the Generation of Random Normal Deviates", Annals of Mathematical Statistics 29(2), 610-611 | https://projecteuclid.org/euclid.aoms/1177706645 | 2026-11-05 | Project Euclid record (open access): title, authors, volume 29, issue 2, June 1958, pp. 610-611, DOI 10.1214/aoms/1177706645; MathWorld's citation gives volume 28, a typo against the publisher's record | s04 text, omsources |
| F2 | NumPy's Generator draws normals with a 256-step Ziggurat method, so its values differ from the legacy functions' | NumPy documentation, "What's New or Different" | https://numpy.org/doc/stable/reference/random/new-or-different.html | 2026-11-05 | "The normal, exponential and gamma generators use 256-step Ziggurat methods which are 2-10 times faster than NumPy's default implementation in standard_normal ..." | after s04 |

## Not from a source

- Every sample is drawn by a seeded generator in a step or exercise.

## What the experiments changed

- `np.prod` of a thousand densities underflows silently, while the closed form with `sqrt(2 pi) ** d` warns of overflow: the step uses the product, which is how the mistake is made in practice.
- At d = 300 `np.linalg.det` did not underflow (2.8e-128); the step uses d = 1000, where it does.
- The two-sensor slice needs 16 million rows to keep 2,873 within 0.1 of both readings.
