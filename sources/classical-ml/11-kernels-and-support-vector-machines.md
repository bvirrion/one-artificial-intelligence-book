# 11. Kernels and Support Vector Machines --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Two rings of points: a linear classifier scores a coin flip. Change one function in the same code, and it scores 99 percent, using features in a space it never computes. Then the same function, with one number wrong, memorises the training set and learns nothing.
- **Sections.** Nearest neighbours; When distance stops working; The widest margin; The dual; The kernel trick; Choosing a kernel, and what it costs.
- **Defines.** k-nearest neighbours; curse of dimensionality; margin; support vector machine; support vector; hinge loss; soft margin; kernel; kernel trick; Gram matrix; RBF kernel.
- **Uses (defined elsewhere).** Book 1 ch. 2: dot product, cosine similarity; Book 1 ch. 27: Lagrange multiplier, dual problem, KKT conditions; ch. 7: feature scaling, boundary; ch. 8: regularisation; forward pointers: approximate nearest neighbours (Book 5 ch. 5), Gaussian processes (ch. 26), neural tangent kernel (Book 3 ch. 29).
- **Listing arc.** s01 new file: k-NN from scratch on two moons; k = 1 and 15; s02 one feature in other units (failure below); s03 new file: distance concentration: ratio of far to near in d = 2, 10, 100, 1000; k-NN accuracy with noise dimensions; s04 new file: linear SVM by subgradient descent on the hinge loss; margin printed; s05 mark support vectors; delete all other points, and refit: the same boundary; s06 the C sweep: soft margin; s07 hand derivation of the dual in text; a small SMO in NumPy, in two listings; s08 new file: an explicit degree-2 feature map and its kernel: equal to machine precision; s09 RBF in SMO on rings; s10 gamma sweep (failure below); s11 a similarity that is not positive semi-definite (failure below): eigenvalues printed first; s12 k-NN against a kernel-weighted vote: the cousin, side by side; s13 agreement with scikit-learn's SVC: same support set, close coefficients; s14 fit time against n to 16 000 (in MEASURED.txt); Gram matrix memory
- **Staged failures.** wrong: k-NN with one column in other units: another neighbourhood, a worse score, no warning; wrong: gamma too large: training 100 percent, test near chance; nolearn: an indefinite similarity: SMO fails to converge or the boundary is meaningless
- **Paper files.** Cortes and Vapnik, 1995, Support-Vector Networks. Reproduction: polynomial kernel on bundled digits, with our measured error, and their results not reproduced. Superseded: on large tables by boosting (ch. 15 to 18) and on images by networks (Book 3 ch. 17). The idea of a kernel survives in Gaussian processes and theory
- **Figures.** margin schematic with support vectors, from a run; RBF boundaries for three gammas; distance concentration against dimension; fit time against n, log-log
- **Lab components.** none
- **Data.** synthetic; scikit-learn bundled load_digits
- **Weekend problem.** The Gram bill. Linear and RBF models on a growing table. Named result: the memory and time of the kernel method against n, and the size at which the Gram matrix alone would no longer fit on this laptop, computed and timed up to where it is safe.
- **Facts to verify.** Cortes and Vapnik 1995 (PDF reachable at link.springer.com, checked 2026-11-05): their data, error rates; Boser, Guyon, Vapnik 1992; Platt 1998 SMO; Phase A probe: SVC fit about 0.02 s at n = 1000 and 3.7 s at n = 16 000, close to quadratic

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Cortes and Vapnik, Support-Vector Networks, Machine Learning 20(3), 273-297, 1995. Soft margin "proposed by Corinna Cortes and Vapnik in 1993 and published in 1995" | Crossref record; Wikipedia, Support vector machine | https://api.crossref.org/works/10.1023/A:1022627411411 ; https://en.wikipedia.org/wiki/Support_vector_machine | 2026-11-05 | NOT READ: the publisher's page refuses automated requests, and third-party copies were not used. Metadata and a secondary account only. The paper file says so, and quotes none of its numbers | pap:cml:kernels-and-support-vector-machines:cortes; omsources |
| F2 | Boser, Guyon and Vapnik 1992 "suggested a way to create nonlinear classifiers by applying the kernel trick to maximum-margin hyperplanes" | Wikipedia, Support vector machine | https://en.wikipedia.org/wiki/Support_vector_machine | 2026-11-05 | secondary account only; paper not read | pap:cml:kernels-and-support-vector-machines:cortes; omsources |
| F3 | Platt 1998, MSR-TR-98-14: SMO breaks the QP into the smallest possible QP problems, solved analytically | Microsoft Research publication page | https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/ | 2026-11-05 | abstract read | section on the dual; paper file; omsources |
| F4 | SVC fit time "scales at least quadratically with the number of samples and may be impractical beyond tens of thousands of samples"; cache_size default 200 (MB) | scikit-learn documentation | https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html | 2026-11-05 | page read | section on cost |

## What the steps changed

- The first SMO tried one partner per row and stopped in two sweeps with a wrong answer. Only the agreement step exposed it (largest gap in alpha 1.0). It now tries partners in order of step size; 36 of 36 support vectors agree.
- Hook prints 0.577 and 1.000, not the brief's coin flip and 99 percent.
- `s16` is the reproduction; the paper's own results are neither read nor quoted, as its text could not be fetched.
- Sklearn does not hold the full Gram: 16 000 rows fit in under a second under its 200 MB cache. So the memory bill is computed, and the Gram build stops at 1.5 GB and prints nan.
