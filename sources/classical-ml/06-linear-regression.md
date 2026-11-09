# 6. Linear Regression --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** A line through a bike-share table predicts daily rentals from temperature. Its error looks acceptable. Plot what it leaves behind, and a clear curve is there: rentals fall on the hottest days. Two more columns, and the coefficient of temperature changes sign without the predictions moving.
- **Sections.** The model and its loss; Reading the residuals; Features you build yourself; The probabilistic reading; Outliers and other losses; What coefficients do not tell you.
- **Defines.** loss function; linear regression; mean squared error; coefficient of determination; basis expansion; one-hot encoding; multicollinearity; Huber loss.
- **Uses (defined elsewhere).** Book 1 ch. 5: least squares, normal equations, rank, projections, residual; Book 1 ch. 7: condition number; Book 1 ch. 28: normal equations, SVD and SGD compared; recall, do not repeat; Book 1 ch. 21: maximum likelihood; Book 1 ch. 18: Gaussians; ch. 5: train and test.
- **Listing arc.** s01 new file: load bike-share day.csv (committed), cnt against temp; s02 add lstsq fit and predictions (recall, one line); s03 add MSE and R-squared on a held-out year or random fold; s04 add binned residuals by temp: the curve shows; s05 add temp squared: the basis expansion; s06 add year, working day and one-hot weather; s07 full one-hot plus an intercept (failure below): solve against lstsq; s08 new file: the probabilistic reading: Gaussian noise, the negative log-likelihood equals MSE up to constants, checked numerically; estimate sigma; s09 add prediction intervals and measure coverage on held-out days; s10 corrupt one day's count (failure below); Huber by reweighted least squares; s11 Laplace noise on synthetic data: MSE against absolute error; s12 add atemp beside temp (failure below); print coefficients, condition number and unchanged predictions; s13 scikit-learn's LinearRegression must agree; a test asserts it
- **Staged failures.** crashes: np.linalg.solve on a rank-deficient design with the dummy-variable trap; lstsq runs and hides it; wrong: one corrupted row moves the slope, the fit metrics barely change; wrong: coefficient reading: correlated temp and atemp flip signs while predictions hold
- **Figures.** cnt against temp with line and curve; binned residuals before and after; coverage of the interval against nominal; coefficient of temp with and without atemp, over bootstrap resamples
- **Lab components.** none
- **Data.** Generated rental-count table, seeded, about 700 days: trend, season, weather and working-day effects, with noise and a few planted outliers; the text says it is generated. No download.
- **Weekend problem.** The rental planner. Features, intervals, a heatwave outside the data. Named result: measured coverage of a nominal 90 percent interval inside the data range and outside it.
- **Facts to verify.** Fanaee-T and Gama 2013/2014 dataset paper, cited as the dataset requires; Huber 1964 reference; Phase A check: the UCI Concrete table ships as .xls, which needs a library we do not have, so it was replaced by this one

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

## Ledger

| # | Claim | Source | URL | Accessed | Evidence | Used in |
|---|---|---|---|---|---|---|
| F1 | Huber, Robust estimation of a location parameter, Annals of Mathematical Statistics 35(1), 73-101, March 1964 | Crossref record 10.1214/aoms/1177703732 | https://api.crossref.org/works/10.1214/aoms/1177703732 | 2026-11-05 | metadata; Wikipedia's Huber loss page misprints the journal and volume | omsources |
| F2 | Huber loss formula, quadratic to delta, linear beyond | Wikipedia, Huber loss | https://en.wikipedia.org/wiki/Huber_loss | 2026-11-05 | formula read; original paper not read | definition |

## What the steps changed

- Hook: the coefficient of temp does not reliably change sign. One resample of 400 goes negative. What the table shows is a range widening from about 3,100 to about 24,000, with predictions unmoved, so the hook and the failure say that.
- `solve` on the rank-deficient normal equations does not raise here: the staged failure is `wrong`, not `crashes`; the output prints that the predictions agree.
- A square does not repair the planted bend: a wave of about 500 is left. Said in the text.
- Bike-share table of the brief and its dataset paper: gone with the data ruling; the table is generated and planted, and no dataset citation is needed.
