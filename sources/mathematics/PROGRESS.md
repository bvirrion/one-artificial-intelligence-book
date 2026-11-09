# Book 1 progress: review log

## Ch. 12, The Chain Rule on Graphs: fresh expert reader, also reading as a beginner, 2026-11-05

Each finding was rechecked before it was acted on. Finding 1 was re-measured by the new step `s08b_two_points.py`.

| # | Kind | Finding | Outcome |
|---|---|---|---|
| 1 | Misleading | The overwrite bug "only halves the gradient" holds for one data point. With two it fits one point and stops at a loss of 1.000. Problem Q12 hid this at a special point. | Fixed: new step, listing and output; Q12 extended to (0, 0); interview 3 corrected |
| 2 | Defect | The proof covered forward only, and backward was asserted. | Fixed: reverse induction added, why multiply and why add explained, a hand trace added |
| 3 | Defect | The theorem had no base case, summed over inputs where it must sum over arrows (`e*e`), and had no differentiability hypothesis. | Fixed |
| 4 | Misleading | "The price of two evaluations" counts visits only. | Fixed: visits and operations separated (2 and about 5). The reader's timing of 3.5 is not quoted, because it varies |
| 5 | Misleading | "Six digits, the most we should expect" was wrong about the cause and the limit. | Fixed: caption and method, rounding scales with L/h |
| 6 | Misleading | "Depth first" reads as always failing; only the pre-order does. | Fixed: pre-order named, and the post-order repair stated and tested |
| 7 | Misleading | "dot travels with the values" and "every node's value must be kept" did not describe the listing. | Fixed |
| 8 | Defect | Exercise 2 pointed to a listing with no slopes. | Fixed |
| 9 | Teaching | "Reverse mode" and "backpropagation" never connected to the chapter's names. | Fixed: one sentence |
| 10 | Teaching | The partial sign is used for local and whole slopes. | Fixed: a sentence separates them, and the hand trace shows 6 + 6 = 12 |
| 11 | Teaching | Why contributions add was never explained. | Fixed: recap here, and added to ch. 11's outline entry |
| 12 | Teaching | Learning rate and gradient descent were undefined. | Fixed: one clause, with a pointer to ch. 25 |
| 13 | Teaching | Listings did not say where blocks go; typed literally, they fail. | Fixed: captions; gate added after Book 5's review |
| 14 | Teaching | Output lines were hidden without notice. | Fixed in `\omoutput` |
| 15 | Teaching | Overloaded words. | Partly: `s, t` in the rule, `M` for data points, "branch" removed, seed defined. Rejected: renaming `a, b` in the code, since the columns are a programmer's usual names and the prose no longer uses them for maths |
| 16 | Misleading, minor | Caption of the count listing, unused N, a promise about Book 3's history. | Fixed |

# Book 1 run log (`sources/BATCH_BOOKS_1-10.md`)

## State

**Book 1 written, 2026-11-05: all 28 chapters, Phase C done, Phase D report sent.** 520 pp (PDF), 0 errors / 0 undefined / 0 overfull; `tools/gates.sh book mathematics` green; `tools/test_code.sh mathematics` green (1 279 tests, 410 outputs rerun, 411 steps, 425 listing ranges); `tools/figdata.sh mathematics` regenerates all 29 figure scripts' CSVs with no diff. Nothing committed. Waiting for the coordinator's checks and readers.

- Brief data: `tools/briefs/book1.py` (28 chapters, 185 terms, no duplicates). `sources/mathematics/NN-*.md` carry each chapter's brief; `DEFINITIONS.md` the map. **`make_briefs.py` never overwrites a ledger file: after editing `book1.py`, edit the chapter's ledger too.**
- Skeleton: 57 pp with TeX Live 2026, 0 errors / 0 undefined / 0 overfull. Chapter numbers come from `part.tex`; the pilot prints as ch. 12 on its own.
- `tools/gates.sh book mathematics` stays red on the empty chapters until they are written; `tools/gates.sh log mathematics` is green.
- Ch. 12 runs pp. 14-26 (13 pp) with 19 listings, plus about 4 pp of solutions: about 17 pp all-in against a budget of 15. A guide for later chapters' density.

## Reading the briefs

"Trial" numbers in a brief came from throwaway scripts in Phase A, on this machine, with casual settings. They are leads: a chapter's step decides. Trials changed these plans:

| Ch. | The outline expected | The trial showed | Plan |
|---|---|---|---|
| 15 (Mauna Loa dropped by the final data ruling: a generated seasonal curve) | A sign bug that trains for a while | Polynomial coefficients explode within 300 steps. A sign on the phase of a seasonal term on real CO2 data falls 270-fold, stalls, and loses the seasons | Fit a generated seasonal curve; the step decides the numbers |
| 22 (SMS dropped: this row and the next no longer apply as numbers) | Logs against underflow | On SMS, the product and logs score the same (0.9867): messages are short | Say so; stage it by joining twelve spam messages |
| 22 | Smoothing against zero counts | Real: caught falls from 0.930 to 0.695 | As planned |
| 24 | Measuring on real text | In-sample order-k entropy (1.56 bits at order 4) beats every compressor (bz2 2.36): it is counting its own answers | Held-out curve added; it is the chapter's best failure |
| 26 | Noise can help | Cost per pass: clear. Reaching a deeper basin: 0/100 at low noise, 70/100 at high noise, and those runs do not settle | Report it; no claim about better minima |
| 28 (Filip restored by the later approval; see Data to approve) | Three methods compared | On NIST Filip, NumPy's default `lstsq` silently drops to rank 10 and gets no digit right; QR gets 8 | QR added to the chapter; digits against a truth computed exactly |
| 21 | Bootstrap | Coverage of 0.0 for the maximum of 50 uniforms | Staged |
| 6 | Orthogonal start stays stuck | On a non-diagonal matrix, rounding frees it by about step 40 | Report both |

## Chapter log

### Ch. 1 Numbers on a Computer (2026-11-05)

18 pp body + 2 pp solutions against a budget of 15. 17 listings, 17 outputs, 7 failures, 3 figures, 3 dated boxes, 11 ledger rows, 62 tests. Gates green. Changes from the brief are in the chapter's ledger file (`## What the experiments changed`): the up-sum error is lost terms minus an overshoot; `np.sum` here equals pieces of 8 192 added plainly; the timer's drift changes sign; the Patriot table reproduces in all six rows from chopping 0.1 to 23 fractional bits. Reason for pages: the 7 failures of the brief each carry a listing and an output.

### Ch. 2 Vectors (2026-11-05)

14 pp body + 3 pp solutions against 15. 15 listings, 15 outputs, 4 failures, 3 figures, no ledger rows, 43 tests (1 reference). Gates green. The hook uses acid rather than energy: the brief's trial neighbours did not reproduce (see the chapter's ledger). The real zero rows make the NaN failure sharper.

### Ch. 3 Matrices as Transformations (2026-11-05)

16 pp body + 3 pp solutions against 16. 15 listings, 15 outputs, 5 failures (one added: a matrix singular on paper that `inv` inverts with no error), 3 figures, 2 ledger rows, 51 tests. Gates green. Exercise 8 found that a round trip favours nearest lookup over bilinear (5.2 against 13.3), while against a known truth bilinear is ten times better: the exercise now asks why. The problem's law is exact, 2 sigma / sin(phi).

### Ch. 4 Matrix Multiplication and Broadcasting (2026-11-05)

14 pp body + 2 pp solutions against 15. 15 listings, 15 outputs, 5 failures, 3 figures, 1 ledger row, about 40 tests. Gates green. The bug's grid lands exactly on the flat line; ex. 8 proves it. See the ledger.

### Ch. 5 Linear Systems and Least Squares (2026-11-05)

13 pp body + 3 pp solutions against 16. 14 listings, 14 outputs, 5 failures, 3 figures, 2 ledger rows. Gates green. See the ledger for what the runs changed.

### Ch. 6 Eigenvalues and Eigenvectors (2026-11-05)

14 pp body + 2 pp solutions against 16. 14 listings, 14 outputs, 5 failures, 3 figures, 2 ledger rows, 37 fast tests. Gates green. The norm, not the vector, is the first to overflow (step 277 against step 553). The problem gained an optimistic case. `contour gnuplot` needs shell escape, so the form curves are computed.

### Ch. 7 The Singular Value Decomposition (2026-11-05)

14 pp body + 2 pp solutions against 16. 14 listings, 14 outputs, 4 failures, 3 figures, 3 ledger rows, 45 fast tests. Gates green. Eckart and Young's paper is a scan: its abstract was read through Crossref, and the print attributes only the setup to it. The full_matrices failure is a byte count, not a real out-of-memory crash, and says so. Problem Q16 is left for the reader, and the solution says so.

### Ch. 8 Index Notation and Einsum (2026-11-05)

14 pp body + 3 pp solutions against 15. 14 listings, 14 outputs, 4 failures, 3 figures, 6 ledger rows, 33 tests. Gates green. Greedy lost to optimal on 368 of 500 random chains of five, up to 17.74 times. The timing ratio on a big chain is about 10 where the rule says 37. The print does not call Einstein's 1916 paper the first use, since the Princeton note could not be read.

### Ch. 9 Project: Compress an Image and Rank a Small Web (2026-11-05)

17 pp body + 2 pp solutions against 20. 16 listings, 16 outputs, 4 failures, 4 figures, 4 ledger rows, 1 dated box. Gates green. The real graph is 170 chapters, 832 links, 25 steps; it has no cycles at all, and its second eigenvalue predicts 24.0 steps. `data/mathematics/math_links.csv` and its script are new, derived from One Math Book. Brin and Page's formula was read through a slide transcription, as the paper's hosts refused or held scans; the print says only what the transcription supports. Google is not in `tools/firm_names.txt`: appending could turn other books' gates red.

### Ch. 10 Derivatives You Can Check (2026-11-05)

12 pp body + 3 pp solutions against 15. 14 listings, 14 outputs, 4 failures, 3 figures, no ledger rows, 36 tests. Gates green.

**Page projection at ch. 10:** chapters 1 to 10 take 171 pp against 159 in the outline (+7.5%). Not compressed. At this rate the 28 chapters take about 484 pp against 450. Reason: full failures with listing and output; the gate's direction is under-length, so nothing is cut.

### Ch. 11 Gradients (2026-11-05)

14 pp body + 2 pp solutions against 15. 14 listings, 13 outputs, 4 failures, 3 figures, no ledger rows, 34 tests. Gates green. The integer failure prints 50 000 and 150 000, not the brief's slope of 0: `up[i] += h` truncates back to 1 and `down` truncates to 0. At large d the random hiker is worse than the captured fraction predicts, since a fixed move also costs its own square. Ch. 12 says the additive rule in its own words, so ch. 11 says "runs on this rule", not "word for word".

### Ch. 13 Matrix Calculus (2026-11-05)

14 pp body + 2 pp solutions against 16. 16 listings, 16 outputs, 4 failures, 2 figures, 2 ledger rows, 46 tests. Gates green. The wrong order on rectangular Jacobians does not always crash: 2 to 3 then 3 to 2 runs and gives 3 by 3. The timed chain has a ratio well below the count of 270, so the text separates counts from seconds. The vector form of `2 e x_i` is delivered.

### Ch. 14 Curvature (2026-11-05)

15 pp body + 2 pp solutions against 15. 15 listings, 14 outputs, 4 failures, 3 figures, no ledger rows, 45 tests (2 reference). Gates green. Power iteration needs 200 products, not 60, because the top eigenvalues are close. Part IV of the problem finds that on x^4 the largest stable factor is exactly 3 times what 2/curvature predicts from the start.

### Ch. 15 Project: Fit a Curve with Hand-Derived Gradients (2026-11-05)

17 pp body + 2 pp solutions against 20. 19 listings, 18 outputs, 4 failures, 4 figures, 1 ledger row (SciPy `least_squares` docs), 47 tests. Gates green. The data are generated (trend 340, 16, 1.2; amplitude 3; phase 1; noise 0.3), as ruled, so the brief's Mauna Loa arc is not used; the curvature limit of the raw problem (0.0596) is what the descent's factor came from; the wrong phase sign falls 229-fold and settles with the amplitude at 0.006, a quarter turn from the true phase. `lab/gradcheck.py` written here (h = 1e-5, extra `names` and `h` arguments; `INTERFACES.md` not edited). Running head too long: `\chaptermark{Project: Fit a Curve by Hand}`. Fig. 15.1's right panel had its y-range off the data on first reading: fixed.

### Ch. 16 Probability by Simulation (2026-11-05)

13 pp body + 2 pp solutions against 15. 15 listings, 15 outputs, 4 failures, 3 figures, 2 ledger rows (NumPy generator docs), 41 tests. Gates green. Doors: switching wins 0.666 with the classic host and 0.499 with a host who opens at random. The conditional estimate prints its kept rows, as the empty-condition failure asks.

### Ch. 17 Random Variables and Expectations (2026-11-05)

15 pp body + 3 pp solutions against 16. 14 listings, 14 outputs, 4 failures, 3 figures, no ledger rows (the hook's table is invented and says so), 69 tests (2 reference). Gates green. Owner duties met: Poisson process defined (B8.14); means multiply and independent variances add, in Book 5 ch. 7's form, with the dot product of d terms printed at variance 99.9 for d = 100; the zero-mean product proof promised by ch. 3; covariance defined (ch. 4, ch. 8); ch. 2's 1/sqrt(d) made exact in exercise 4. PyTorch's `var` default is printed by s06, not cited. The heavy-tail mean goes 24, 53, 32, 33. The best checkpoint interval by search is 135 against the formula's 141. LaTeX trap: `$E[XY]$` inside an `\omcode` caption is fatal (`\ttfamily invalid in math mode`); captions avoid brackets in math.

### Ch. 18 Gaussians (2026-11-05)

17 pp body + 3 pp solutions against 16. 16 listings, 16 outputs, 5 failures, 4 figures, 2 ledger rows (Box and Muller 1958 via Project Euclid; NumPy's "What's New or Different" page for the Ziggurat method), 56 tests. Gates green. Owns the Cholesky factor (ch. 6's solution now points here and to ch. 28). The product of a thousand densities underflows to 0.0 silently, and the log-density is the cure; at d = 1000 the determinant prints 0.0 while the log-determinant is -978.35. Fig. 18.1's ybar legend needed `area legend`; fig. 18.4's caption was rewritten after reading the page. The omsources quotes were eaten by an unquoted shell heredoc and restored.

### Ch. 19 Bayes' Rule (2026-11-05)

14 pp body + 3 pp solutions against 15. 15 listings, 15 outputs, 4 failures, 4 figures, 2 ledger rows (Bayes's essay via a transcription, with "Read Dec. 23, 1763"; cut-the-knot after Feller for the rule of succession), 49 tests. Gates green after one overfull line in the solutions was reworded. The brief's Casscells study is not quoted, so not cited. A pgfplots legend entry with a comma (`Beta$(1, 1)$`) crashes: brace it. Fig. 19.3's "no flips" and "1 flip" curves were two greys hard to tell apart at 130 dpi: the first is now dashed.

### Ch. 20 Limit Theorems and Monte Carlo (2026-11-05)

13 pp body + 3 pp solutions against 15. 14 listings, 14 outputs, 3 failures, 4 figures, 2 ledger rows (Metropolis and Ulam 1949, read from a JSTOR scan; Owen's ch. 9 for the effective sample size and its limits), 54 tests (3 reference). Gates green. The brief's trial numbers were leads only: the narrow proposal gives 0.40 +- 0.04 with an ESS of 886. The text no longer says the name came from the casino: the 1949 paper doesn't say so. Kish's name for the ESS formula is EXCLUDED (not found in Owen's chapter). s08 at d = 1 was trivial and became d = 3. The weekend problem reports 200 runs per proposal, not one seeded run (one run landed 3.5 standard errors off). Figure reads: fig. 20.3's first panel had bars cut at 0.6 (now 0.92); fig. 20.4's legend crowded the proposal's peak (axis raised).

**Page projection at ch. 20:** chapters 11 to 20 take 171 pp (body + solutions) against 158 in the outline: 16, 17 (the pilot), 16, 17, 19, 15, 18, 20, 17, 16. Chapters 1 to 20 take 342 pp against 317 (+7.9%). Not compressed: no depth to restore. At this rate chapters 21 to 28 take about 144 pp against 133, and the book about 486 pp of chapters against 450, plus front matter and index. The excess is the same as at ch. 10: full failures with their listing and output.

### Ch. 21 Estimation (2026-11-05)

15 pp body + 3 pp solutions against 16. 15 listings, 15 outputs, 5 failures, 4 figures, 3 ledger rows (Fisher 1922 and Efron 1979, read from scans hosted by third parties; Bickel and Freedman 1981 from its Crossref abstract only), 46 tests. Gates green after the quote gate counted the primes of `\ell''` in the solutions as quotes: now `\ell^{\prime\prime}`. The weekend problem's coverages were first simulated and one landed 3 standard errors from the truth: they are now exact binomial sums. An exercise's long-run standard error formula was wrong in my draft and corrected to $1/((1-\phi)\sqrt n)$ before printing. Who first used the maximum of uniforms as the bootstrap's counter-example, and the history of Student's t, are EXCLUDED. Figure reads: fig. 21.1's 0 and 0.4 tick labels collided in the corner (0.4 dropped); fig. 21.3's range cut an interval (widened).

### Ch. 22 Project: A Naive Bayes Spam Filter (2026-11-05)

20 pp body + 4 pp solutions against 20. 21 listings (22 with a file printed in two parts), 18 outputs, 4 failures, 4 figures (one TikZ pipeline), 1 ledger row (scikit-learn's naive Bayes documentation), 50 tests. Gates green. No messages are downloaded: a seeded generator with our own word lists makes 5 000 of them, and the text says so. My first generator was too easy (99.6% accuracy, nothing to learn from): retuned before any text was written. The acceptance test runs on the filter and on three broken copies, and each copy fails a named check. Hook claims were checked against the outputs and two were corrected (41% let through, not "more than half"; ten words hide 97%). Figure reads: the legends of figs. 22.2 and 22.3 covered curve and points: moved outside the plots.

### Ch. 23 Entropy and Cross-Entropy (2026-11-05)

18 pp body + 4 pp solutions against 15. 15 listings, 15 outputs, 4 failures, 1 paper file (Shannon 1948), 4 figures (one TikZ Huffman tree), 2 ledger rows (Shannon's paper from the Harvard-hosted reprint; Huffman 1952 from Crossref and a scan with no text layer), 53 tests. Gates green. Over budget by 3 pp: the chapter carries the paper file, Huffman's code built and run, and the bigram model's likelihood three ways; the compressor comparison moved to ch. 24, which owns it. Corrections before print: H(p) was briefly computed on a smoothed distribution (4.2793): s08 now uses raw frequencies over the prose's 50 symbols; a negative zero in s01 (now log2(1/p)); "no measure before 1948" became Hartley and Nyquist; the arithmetic-coding sentence softened; label smoothing points to Book 3 ch. 13. Figure reads: the tree's leaves and two tick labels collided in drafts: spaced.

### Ch. 24 KL Divergence and Mutual Information (2026-11-05)

16 pp body + 4 pp solutions against 15. 15 listings, 15 outputs, 4 failures, 4 figures, 4 ledger rows (Kullback and Leibler 1951 from Crossref only; Paninski 2003 eq. 4.6; the SciPy 1.15.3 and PyTorch 2.14 docstrings; Shannon's 50% redundancy), 47 tests (19 behaviour and solutions, 28 prose claims). Gates green after two fixes: `$[-1, 1]$` in an omcode caption killed the build (`\ttfamily invalid in math mode`), and `"mean"`/`"batchmean"` tripped the quote gate. The brief's compressor story was reversed by the runs: compressing held-out text after the training text, bz2 (2.20 bits) beats the best count model (2.51). The counting-bias prediction overshoots below about 300 pairs, not 1 000 as I first wrote. Figure reads: all four clean at 130 dpi.

### Ch. 25 Gradient Descent and Conditioning (2026-11-05)

14 pp body + 3 pp solutions against 16. 12 listings (one file printed in two parts), 11 outputs, 4 failures, 4 figures, 1 ledger row (Lemaréchal 2012 on Cauchy 1847; Cauchy's note itself not read), 44 tests (10 behaviour with mutants, 9 solutions, 25 prose claims). Gates green after the quote gate counted `\varphi''`. Ch. 14's regimes are recalled in one paragraph, not re-run; momentum, schedules and feature scaling are pointers. The runs changed the brief's story in three places: the lucky start is lucky at rate 1/k, not at the best rate; metres and grams give k = 2.6e12 (the uncentred mass column beside the intercept), not 1e6; and a warm-started backtracking search was needed to make the Rosenbrock comparison fair (77 245 evaluations restarting from rate 1, 18 264 warm). Figure reads: fig. 25.1 needed its own vertical scale per panel (the k = 100 zig-zag was invisible); fig. 25.4's caption described marks that weren't there: rewritten.

### Ch. 26 Stochastic Gradients (2026-11-05)

15 pp body + 4 pp solutions against 15. 12 listings, 12 outputs, 4 failures, 4 figures, 2 ledger rows (Robbins and Monro 1951 from Crossref and a third-party-hosted JSTOR scan whose text layer is garbled; Bottou and Bousquet 2007 from the NeurIPS PDF), 47 tests. Gates green. Data: a seeded 100 000 x 20 regression generated in the script. The runs corrected three of my own drafts: SGD reaches excess 0.01 within a tenth of a pass, not a twentieth (80 times less work, not 100); the running average lowers the floor more than tenfold, not a hundredfold; the noisy double well sends 58% and 68% of runs to the deep basin, not most. Shuffled passes on n = 1 000 end ten times below the floor formula, which holds for drawing with replacement: exercise 26.2 measures both and explains why. s11 was renamed `stationary`: in one dimension the point is a maximum, not a saddle. Figure reads: fig. 26.1's prediction line was invisible under the points (now dashed, thick); fig. 26.2's caption overstated the early gain; fig. 26.4's marks were too small to tell apart.

### Ch. 27 Convexity and Constraints (2026-11-05)

16 pp body + 3 pp solutions against 16. 12 listings, 12 outputs, 4 failures, 4 figures, 3 ledger rows (Boyd and Vandenberghe's free edition, sections 4.2.2, 5.2.3, 5.5.3 and Example 5.2; Kuhn and Tucker 1951 through its bibliography, not read; the SciPy 1.15.3 docstrings), 36 tests. Gates green after `xtick={1,...,6}` tripped the drafty gate (it counts `...`). The first wrong-sign example had an unbounded feasible set: a constraint was added so both signs give finite answers. The SVM-dual exercise lost its bias term: with it, projected gradient ascent on the box did not converge to the stated digits; through the origin it does, with one support vector. `scipy.optimize.minimize`'s default tolerance left a 1e-4 difference in the maximum-entropy check: `ftol` 1e-14 in the listing. Figure reads: all four clean at 130 dpi.

### Ch. 28 Project: Fit a Regression Three Ways (2026-11-05)

17 pp body + 5 pp solutions against 20. 17 listings (one file printed in two parts), 15 outputs (s02 defines a function and prints nothing), 4 failures, 4 figures (one from measured timings, `bench_speed.py` with a `.meta` sidecar, not rerun by `figdata.sh`), 1 dated box (`lstsq`'s rcond default), 5 ledger rows (NIST's Longley, Filip and certification-method pages; NumPy 2.2's `lstsq` page and the installed binary's LAPACK symbols; Householder 1958 through Crossref only), 58 tests. Gates green. Data: NIST Longley and Filip as approved, plus a seeded synthetic set and synthetic timing grids. Every trial number of the brief held (7.38, 10.93, -0.02, rank 10 and -0.03, 5.66, 8.10). The runs changed four things: classical Gram-Schmidt by hand fails on Filip like the normal equations (so the rescue is NumPy's Householder QR, and modified Gram-Schmidt is an exercise at 4.92 digits); rescaling and translating back gives 13.77 digits, more than any solver on raw columns; an exact duplicate column raises `LinAlgError`, so the silent failure is the same column in two units; SGD with a curvature-tied rate stalls rather than diverges, so the divergence uses fixed small rates. The acceptance test runs two mutants (lstsq's default rcond as the rescue; the year counted from 1900), each failing a named check. Ch. 6's solution promised that ch. 28 uses Cholesky: exercise 28.1 now shows Cholesky failing on Filip's computed X^T X. The weekend problem's rule, with the condition number after scaling columns, was tested on both datasets before it is stated (Longley within 0.5 and 0.65 digits; Filip pessimistic by 1.8 for QR). Figure reads: fig. 28.1's legend touched the curve (moved to the empty lower right); the others clean.

**Book total:** 520 pp in the last build (body chapters 1 to 28, solutions, index and front matter) against an outline budget of 450 for the chapters.

## Owner duties to the pilots

- Ch. 10 teaches central differences as nudge up, nudge down, two evaluations (ch. 12 line 3).
- Ch. 11 states the additive rule in ch. 12's words: small changes add, each scaled by its local slope; and the partial sign.
- Ch. 13 turns ch. 12's `2 e x_i` into vector form, as its last sentence promises.
- Ch. 25 keeps ch. 12's clause: move each weight against its slope; the factor is the learning rate.
- Ch. 17 gives Book 5 ch. 7's proof its tools (independent terms: means multiply, variances add) and owns the Poisson process that Book 8 ch. 14's weekend problem uses undefined.
- Ch. 23 derives the uniform model's loss, ln K (Book 5 ch. 7 predicts ln 512).

## Open questions for the sync

1. **SMS Spam Collection (ch. 22): dropped.** See "Data to approve" for the final data ruling.
2. **`lab/gradcheck.py`:** reserve it, or keep the helper local to ch. 15.
3. Contested terms: see the Phase A report.

## Data to approve

Final user ruling, 2026-11-05 (run file, "Choosing data" and Sync decision 5): no dataset is downloaded. Chapters generate a small seeded sample and say so, use our own text, or a table bundled with scikit-learn. Ch. 22 generates its messages (no Spambase, no SMS). Ch. 15 generates its seasonal curve (no Mauna Loa). Ch. 28 was to use a generated ill-conditioned problem; the later approval below restores NIST's Longley and Filip for it. Nothing else has been fetched.

| Ch. | Dataset | Host | Contents | State |
|---|---|---|---|---|
| 28 | Longley and Filip (2 987 and 4 867 bytes, with certified values) | itl.nist.gov (NIST StRD) | Longley: yearly US economic aggregates. Filip: a measured curve fitted by a degree-10 polynomial. No records of people | **Approved**, as relayed by the coordinator, 2026-11-05. Fetched those two files only, into `data/mathematics/`, with `LICENSES.md`. Not committed: the tree is left for the user |

## What Book 7 must contain

- Ch. 6: float16, bfloat16, mixed precision (Book 1 ch. 1 points there in one sentence).
- Ch. 3: what a GPU is (Book 1 ch. 1, one clause).
- Ch. 12: BLAS (Book 1 ch. 4 and ch. 28, one clause each: why `@` beats a Python loop).

## For the shared docs

- pgfplots `contour gnuplot` fails in this build (no shell escape): compute level curves in the figure script.

- `tools/briefs/book<N>.py` has no field for what a laptop can show: put it in `arc` as a last item.
- Terms likely to need `STOP` or `DROP` at Phase C, being ordinary English: bias, event, shape, matrix, vector, norm, prior, odds, bit, nat, surprise, epoch, probability, residual, posterior, likelihood, shear, projection.
- Bundled scikit-learn images: use `china.jpg` only. The README's attribution for `flower.jpg` names one photographer and links another.
- Term links break every prose test that greps the chapter source: after Phase C, 19 of 28 chapters' `test_prose_numbers.py` failed until they unwrapped `\omterm{label}{text}` first (same regex as `tools/termlink/wrap.py`). Write prose tests that unwrap from the start.
- `tools/termlink/protect.py` does not protect `\texttt{...}`: it linked `np.einsum`, a `bits` identifier and the file name `exercises/epochs.py`. Book 1 protects it through `EXTRA_PROTECT`; a shared rule would serve every book.
- An `\omcode` range past the end of its file builds without complaint and passes the step gate; only `test_code.sh`'s range check catches it.
- `test_code.sh` flags an exercise file named like a lab or standard-library module (`schedules.py`); renamed `rate_schedules.py`.
- The quote gate counts `''` (write primes as `^{\prime\prime}`) and straight `"` in prose; the drafty gate counts `...` even in `xtick={1,...,6}`.
- Measured figures: `figures/bench_*.py` writing `measured_*.csv` plus a `.meta` sidecar (Book 3's convention), so `figdata.sh` never reruns them.

## Phase C (2026-11-05)

- Term links: `STOP` holds 33 everyday words (matrix, vector, probability, gradient, derivative, rank, residual, prior, ...), linked only in their own chapter; `EXTRA_PROTECT` masks `\texttt`. 2 304 links in 56 files (2 302 to definitions, 2 to propositions), 167 linkable terms.
- `tools/gates.sh book mathematics`: green. Build 0 errors, 0 undefined, 0 overfull, 520 pp.
- Prose tests unwrapped (above); 7 `\omcode` ranges in ch. 28 trimmed to their files; `schedules.py` renamed.

## Main-session verification (2026-11-05, 23:40)

- Clean TeX Live 2026 build (`latexmk -C` first): 520 pp, 0 errors / 0 undefined / 0 overfull. `tools/gates.sh book mathematics` green. `tools/test_code.sh mathematics` green: 28 directories, 425 listings, 411 steps, 410 outputs rerun byte for byte, 360 chart CSVs.
- Solutions recomputed by hand: ch. 18 and ch. 23 in full, both weekend problems included. No error.
- Fifteen figure pages read at 130 dpi (pp. 43, 52, 54, 66, 72, 82, 110, 141, 204, 224, 238, 296, 313, 342, 379), values checked against the outputs and by hand. No collision, no wrong value.
- One fix, made by the main session: ch. 9, Output 9.12 printed the lowest rank as 0.0188 and the floor as 0.0187 while the figure says page 7 holds exactly the floor. Both are 0.01875, from `1 - 0.85` and the literal `0.15` rounding to either side; the caption now says so.
- Shared fixes from this report: `\texttt` is protected in `tools/termlink/protect.py` for every book; `lab/gradcheck.py`'s signature is frozen in `code/lab/INTERFACES.md`.
- Closed: verified, not read in full. No fresh readers (user ruling).
