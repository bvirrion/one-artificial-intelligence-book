# 22. Project: A Naive Bayes Spam Filter --- brief and source ledger

## Brief

- **Kind.** project (20 pp)
- **Hook.** Always answer not spam: 87 per cent right on real text messages. So a filter must beat that. A filter without smoothing lets through about 30 per cent of the spam, four times as much as the same filter with it.
- **Sections.** The goal and the acceptance test; Stage 1: the messages; Stage 2: Bayes with a naive assumption; Stage 3: an honest split; Stage 4: the zero; Stage 5: the long message; Stage 6: probabilities we should not believe; Stage 7: the cost of a mistake; Stage 8: breaking it; What this does not prove.
- **Defines.** naive Bayes classifier; additive smoothing; log-sum-exp.
- **Uses (defined elsewhere).** Bayes' rule, conditional independence (ch. 16, 19); underflow, logs (ch. 1, 19); train and test split (Book 2 ch. 5, recalled in a sentence); precision and recall (Book 2 ch. 9: described in plain words as flagged-and-right and caught, names with a pointer); calibration (Book 2 ch. 27, a pointer).
- **Listing arc.** Acceptance: (1) test accuracy above the always-not-spam baseline; (2) a 500-word message scores without underflow; (3) log scores match scikit-learn's MultinomialNB to 1e-9 with the same smoothing (reference test, needs the download); (4) mutant tests: removing the log, the smoothing or the split each makes a named assertion fail; s01 tools/fetch_data.py mathematics; class counts (trial: 5574 messages, 747 spam); the baseline 0.873 on the held-out set; s02 a small tokeniser and word counts per class. Print aggregates only: never a message that is not spam, and no digits of any message; s03 Bayes with independent words, from ch. 16 and 19; s04 the product classifier; s05 a split of 4000 and 1574; train on one and score on the other; s06 three numbers in plain words (trial with alpha = 1: accuracy 0.987, flagged-and-right 0.964, caught 0.930); s07 no smoothing: a word unseen in one class gives probability zero (trial: caught falls to 0.695, accuracy 0.957); s08 add-one smoothing; a sweep of alpha; s09 the product on short messages works exactly as well as logs (trial: same 0.9867). Say so: the corpus's messages are short, and only 5 exceed 100 tokens; s10 so stage the real case: join twelve spam messages. Both class products reach 0.0, the tie falls to not spam (expected; run it), and the longest spam is the one let through; s11 logs; the same message scored properly; s12 posteriors with log-sum-exp: nearly all at 0 or 1. Dependent words are double-counted (recall ch. 19); bin and compare with the observed share; s13 thresholds and the cost of a lost message; s14 padding: add common not-spam words to spam and measure the fall in caught messages. Harmless by construction, since these are the corpus's own words; s15 counting the test set in the vocabulary or counts, and how much that changes the score (print it; it may be small); s16 the words with the largest log-odds, filtered for personal detail by the rule of s02; s17 scikit-learn as a reference; the acceptance tests; Laptop: all in seconds; the data is 203 kB. CI has no network, so every test that needs the file is `reference`, with an unmarked test on a small invented corpus beside it
- **Staged failures.** wrong: an accuracy that always-no would match; wrong: unsmoothed zero counts; wrong: underflow makes both classes tie; wrong: overconfident posteriors
- **Figures.** chart: alpha against the three numbers; chart: reliability of the posterior, binned; chart: caught share against padding words; schematic: the pipeline from message to score
- **Data.** Generated in the script: seeded synthetic messages from our own word lists, with a known generator, and the text says so (final data ruling, 2026-11-05: no dataset is downloaded). No SMS Spam and no Spambase. The trial numbers in the arc came from SMS and do not apply; the arc is rebuilt when the chapter is written.
- **Weekend problem.** The cost of a lost message. Named result: the break-even threshold, flag when P(spam) > c_fp/(c_fp + c_fn), derived, then evaluated on the test set for three cost ratios, and what overconfident posteriors do to it.
- **Facts to verify.** Almeida, Gomez Hidalgo and Yamakami 2011 for the dataset; UCI licence page, and the corpus readme's terms; Sahami et al. 1998 and Graham's A Plan for Spam 2002, for the history, if mentioned; scikit-learn MultinomialNB docs

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | scikit-learn's MultinomialNB estimates P(x_i given y) as (N_yi + alpha)/(N_y + alpha n); alpha = 1 is called Laplace smoothing and alpha < 1 Lidstone smoothing | scikit-learn developers, "Naive Bayes", scikit-learn 1.9.1 documentation, section 1.9.2 | https://scikit-learn.org/stable/modules/naive_bayes.html | 2026-11-05 | "The parameters theta_y are estimated by a smoothed version of maximum likelihood, i.e. relative frequency counting: theta_yi = (N_yi + alpha)/(N_y + alpha n) ... Setting alpha = 1 is called Laplace smoothing, while alpha < 1 is called Lidstone smoothing." | additive smoothing definition, stage "The acceptance test", omsources |

## EXCLUDED

- The dataset facts in the brief (Almeida et al. 2011, the UCI page, the SMS corpus readme): no dataset is used, per the 2026-11-05 ruling, so none is cited.
- The history (Sahami et al. 1998; Graham, A Plan for Spam, 2002): not told, so not read.

## Not from a source

- Every message is generated by `steps/s01_messages.py` from word lists written for this book, with made-up rare words built from syllables. The text says so; no real message, e-mail or SMS appears.
- The share of spam (0.13) echoes the brief's hook but is a setting of the generator.

## What the experiments changed

- The brief's trial numbers came from the SMS corpus and do not apply; the arc was rebuilt on the generator.
- The generator's mix was tuned once, before any chapter text, so that the filter is good but not perfect: common words 55%, own class 35%, the other class 5% of draws (first try: 0.996 accuracy, too few mistakes to study; the chosen mix gives 0.978).
- The acceptance check (1) asks for 80% of spam caught as well as beating the baseline: accuracy alone did not fail the unsmoothed copy (0.919 > 0.867).
- `score_log` returns minus infinity for a zero probability instead of raising, so the unsmoothed copy can be scored at all.
- The overconfidence is modest on the 0.1-wide reliability scale; the text reports it where it is large, in the tails (4 spam where the posteriors predict 1).
- A threshold chosen on the 1 000-message validation set lost 4 good test messages at cost ratio 100: kept as a finding of the weekend problem.
