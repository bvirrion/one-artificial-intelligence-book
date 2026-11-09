# 22. Graphical Models --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Your lawn is wet. It may have rained, or the sprinkler may have run. You learn that the sprinkler ran, and the chance of rain falls, though the sprinkler has no effect on the weather. We compute that drop exactly, then scale the same idea to a casino's dice, where a tiny algorithm finds when the house switched to a loaded one.
- **Sections.** A joint distribution as a graph; Inference by enumeration and elimination; Explaining away; Hidden Markov models; Forward-backward; Viterbi; Learning without labels.
- **Defines.** Bayesian network; explaining away; variable elimination; hidden Markov model; forward algorithm; forward-backward algorithm; Viterbi algorithm; Baum-Welch algorithm.
- **Uses (defined elsewhere).** Book 1 ch. 9: Markov chain, stationary distribution; Book 1 ch. 16: conditional probability, conditional independence; Book 1 ch. 19: Bayes' rule; Book 1 ch. 22: log-sum-exp; ch. 21: EM; forward pointers: n-gram models (Book 5 ch. 1), Markov decision processes (Book 4 ch. 2), attention alternatives (Book 5 ch. 17).
- **Listing arc.** s01 new file: sprinkler network: tables, joint by product; sum to 1 (test); s02 add enumeration: P(rain | wet); s03 add evidence of sprinkler: explaining away, numbers printed; s04 rejection sampling against exact; s05 new file: a chain of n binary nodes: enumeration against variable elimination, operations counted; s06 new file: dishonest casino sampler (synthetic); s07 add the forward algorithm; check against 2^T enumeration at T = 12; s08 T = 2000 with raw probabilities (failure below); scaling, in logs; s09 add backward; posteriors per roll; accuracy; s10 add Viterbi; compare path accuracy; s11 a transition forbidden to the model (failure below): the posterior-decoded path uses it; s12 Baum-Welch on 5000 rolls; log-likelihood monotone (test); s13 state labels swapped, and a poor start (failure below); s14 hmm parameters recovered, in a table, against truth
- **Staged failures.** nolearn: forward with raw probabilities: likelihood underflows to exactly 0 for long sequences, and every posterior is nan; wrong: posterior decoding gives a state sequence of probability zero; wrong: Baum-Welch converges to a local optimum with fair and loaded mixed; likelihood alone looks fine
- **Figures.** network as a DAG with its tables; HMM trellis with a Viterbi path, from a run; posterior P(loaded) against roll, with true regimes; Baum-Welch log-likelihood across starts
- **Lab components.** none
- **Data.** synthetic
- **Weekend problem.** The loaded die audit. Named result: the number of rolls in a loaded stretch needed for the posterior to pass 0.9, by the log-odds drift formula and by simulation.
- **Facts to verify.** Pearl 1988; Rabiner 1989 tutorial; Viterbi 1967; Baum et al. 1970; Durbin, Eddy, Krogh, Mitchison 1998 for the casino example

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Jurafsky and Martin, Speech and Language Processing, appendix A, Hidden Markov Models (draft of 2026-08-19): N^T hidden sequences, the forward algorithm is O(N^2 T); Baum-Welch (forward-backward) is a special case of EM, citing Baum 1972 and Dempster et al. 1977; HMMs developed by Baum and colleagues (Baum and Petrie 1966, Baum and Eagon 1967); the Viterbi algorithm discovered independently in several fields (Viterbi 1967, Vintsyuk 1968, Needleman and Wunsch 1970, and others, after Kruskal 1983); the three-problem framing after Rabiner 1989 | Authors' site (Stanford) | https://web.stanford.edu/~jurafsky/slp3/A.pdf | 2026-11-05 | read: the forward section and the historical notes | Hidden Markov models; Forward-backward; Viterbi; Learning without labels; omsources |
| F2 | Baum, Petrie, Soules and Weiss, A Maximization Technique Occurring in the Statistical Analysis of Probabilistic Functions of Markov Chains, The Annals of Mathematical Statistics 41(1):164-171, 1970 | Crossref metadata | https://api.crossref.org/works/10.1214/aoms/1177697196 | 2026-11-05 | metadata only; the Project Euclid page returned no text | Learning without labels (name and year only); omsources |
| F3 | Viterbi, Error bounds for convolutional codes and an asymptotically optimum decoding algorithm, IEEE Transactions on Information Theory 13(2):260-269, 1967 | Crossref metadata | https://api.crossref.org/works/10.1109/TIT.1967.1054010 | 2026-11-05 | metadata only | Viterbi (name, year, field); omsources |
| F4 | Rabiner, A tutorial on hidden Markov models and selected applications in speech recognition, Proceedings of the IEEE 77(2):257-286, 1989 | Crossref metadata | https://api.crossref.org/works/10.1109/5.18626 | 2026-11-05 | metadata only | omsources |
| F5 | Durbin, Eddy, Krogh and Mitchison, Biological Sequence Analysis: Probabilistic Models of Proteins and Nucleic Acids, Cambridge University Press, 1998; covers hidden Markov models for sequence analysis | Crossref metadata with abstract | https://api.crossref.org/works/10.1017/CBO9780511790492 | 2026-11-05 | metadata and abstract; the book not read, so its casino numbers are not used: ours are our own | Hidden Markov models (the casino named as a textbook example); omsources |

## EXCLUDED

- Pearl 1988: Crossref returned 429; not cited in print. The Bayesian network is defined without attribution.
- The casino's numbers in Durbin et al.: the book was not read; the chapter's numbers are declared ours.
- Rabiner's scaling recipe: the tutorial was not read; the scaled recursion is derived in the text.

## What the steps changed

- Rejection sampling on rare evidence (wet = 0, sprinkler = 1, neighbour = 1) keeps 217 of 100,000 samples and misses by 0.057: kept as a lesson, not tuned.
- Two-state casino: posterior decoding (0.815) beats Viterbi (0.803) per roll, but switches 82 times against 32 (truth 142); both under-count switches.
- The forbidden-transition failure did not appear with long fair stretches (stay 0.9): 0 uses in five seeds. With a fair stay probability of 0.5 it appears 15 to 31 times per 2,000 rolls; the step uses that model and says so.
- Baum-Welch: the MLE (-8703.89) is above the true tables' log-likelihood (-8709.22); P(6 | loaded) comes out 0.581 against 0.500 while counting with the true states gives 0.496. Unsupervised estimates are far noisier than counted ones; said in the text.
- Starts with identical dice stop after 3 iterations at a fixed point (-8770.11); starts with fast switching creep for 3,000 iterations near -8763.4 (scratch run); 2 of 5 random starts end there.
