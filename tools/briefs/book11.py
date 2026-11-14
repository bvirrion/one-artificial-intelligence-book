"""Phase A briefs of One Artificial Intelligence Book 11, Evaluation and Research Craft. Read by tools/make_briefs.py.

What a step prints decides what the chapter says: every expected result below is a plan. Numbers marked "Phase A scratch"
came from throwaway runs on a loaded laptop (one thread, nice 19, four other writers running) and never go in print.
Facts are leads until a ledger row says otherwise; no arXiv id below has been checked yet.

Both halves of the book answer one question: how do you know what is true about a model? Part I measures models, Part II
takes the measurement into production and onto agents, Part III turns it on our own experiments, Part IV on papers.

The models under evaluation (all already trained and cached by Books 5 and 9; a chapter loads, never trains, them):
  ASSISTANT-BASE  lab.assistant.assistant("base"): Book 9 ch. 5's assistant on BASE. Phase A scratch on 600 generated
                  tasks: 0.84 on the suite (seen words), 0.74 on held-out words, 0.12 on the held-out wordings of
                  lab.tasks.REWORDINGS: a format change moves the score by 0.7. Scoring 600 tasks takes under 2 s.
  ASSISTANT-SMALL lab.assistant.assistant("small"): 0.44, 0.43, 0.03 on the same three sets.
  VARIANTS        the cached Book 9 runs: assistant turns 3 against 6, LoRA against full, loss masks; lab.sft's sft_trial
                  seeds; Book 9 ch. 28's version chain (lab.behaviour). These are the "two models" Part I compares: some
                  differ a lot, some by less than any affordable eval can resolve, which ch. 1 and 2 need.
  POCKET          Book 9's pocket world (lab.pocket): policies, reward models and gold utility, trained in seconds.
  FAST LEARNERS   for Part III, runs cheap enough to repeat hundreds of times: a one-hidden-layer MLP on scikit-learn's
                  bundled digits (Phase A scratch: 0.57 s a run, test accuracy 0.980, seed SD 0.003 over 20 seeds,
                  range 0.975-0.987 on 597 test images) and lab.reasoning's addition models (seconds each).
  GROKKING        ch. 28's modular-addition transformer, built on lab.gpt, cached (see that chapter's risk note).

Evidence tiers, named in every chapter: MEASURED HERE (our models, our evals), MECHANISM ON A STAND-IN (a planted effect in
a toy whose size we chose), NOT REPRODUCED (public reports, benchmarks and papers read, in dated boxes or paper files).
Graders, raters and judges in this book are programs, and print says so every time. No paid API and no external model.

Data: generated tasks (lab.tasks, lab.reasoning, lab.tool_env), our own corpus (lab.corpus, eight aligned languages),
scikit-learn's bundled digits and wine tables. Nothing is downloaded. Real benchmarks (MMLU, SWE-bench, ...) are described
from their papers with ledger rows and never fetched.

Ports: 32000-32999 (steps of chapter N: 32000 + 10 N to + 9; tests: 32500 + 10 N to + 9), used only by ch. 15 if at all.

Lab (proposed at Phase A, frozen at the sync): lab/evalstats.py (ch. 2), lab/harness.py (ch. 6, 8), lab/agentsuite.py
(ch. 11, 16), written in a lab stint before chapter 1 because Book 16 calls them. Chapter code calls them as they stand.
"""

SLUG = "evaluation"
PFX = "ev"
HEAD = "One Artificial Intelligence Book 11 --- Evaluation and Research Craft"

ASSIST = "ASSISTANT-BASE and ASSISTANT-SMALL from lab.assistant (cached, loaded only), generated tasks from lab.tasks"
FAST = "digits MLP (scikit-learn's bundled table, no download) and lab.reasoning addition models; every sweep cached"


def ch(num, slug, title, kind, pages, hook, sections, defines, uses, arc, failures, problem, facts,
       papers=(), figures=(), lab=(), data=ASSIST):
    return dict(slug=f"{num:02d}-{slug}", title=title, kind=f"{kind}, {pages} pp", hook=hook, sections=list(sections),
                defines=list(defines), uses=list(uses), arc=list(arc), failures=list(failures), problem=problem,
                facts=list(facts), papers=list(papers), figures=list(figures), lab=list(lab), data=data)


PART_MEASURING = [
    ch(1, "what-evaluation-is-for", "What Evaluation Is For", "lesson", 15,
       "Two versions of the assistant score 0.84 and 0.83 on 600 tasks. The team ships the first. Rerun on 600 fresh tasks "
       "and the order flips; rerun on the held-out wordings and both collapse to near 0.1. Three evals, three answers, and "
       "none of them was written to support the decision that was taken on it.",
       ["An eval is a procedure, not a number", "The decision comes first", "What the number measures",
        "An eval that cannot change a decision", "Evals that support none", "What this book can and cannot measure"],
       ["eval", "eval item", "decision rule", "construct validity"],
       ["test set, validation set, test-set reuse (B2 ch. 5)", "exact-match rate (B5 ch. 26)", "grader (B9 ch. 16)",
        "held-out template (B9 ch. 2)", "assistant, acceptance test (B9 ch. 5)", "training-time evaluation, cheap signal (B6 ch. 16)",
        "confidence interval, sampling distribution (B1 ch. 21)", "standard error (B1 ch. 20)"],
       ["s01_two_versions: load two cached assistant variants, score each on 600 suite tasks: one number each",
        "s02_fresh_items: the same two on 600 fresh tasks (new seed): does the order hold",
        "s03_wordings: the same two on the held-out wordings: both collapse; which skill was the first eval measuring",
        "s04_item: an eval written as data: items, prompt format, decoding, grader, aggregate (a dict printed whole)",
        "s05_decision: the decision rule written before running: ship B if B beats A by at least m on the suite",
        "s06_noise: rerun each eval on 20 fresh draws of 600 items: the spread of each score and of the difference",
        "s07_cannot_decide: the margin m against that spread: the eval cannot decide between these two versions",
        "s08_can_decide: ASSISTANT-BASE against ASSISTANT-SMALL: the same eval decides at once",
        "s09_what_it_measures: score by family and by wording: the suite number is a mixture weighted by family counts",
        "s10_reweight: the same items reweighted to a product's mix of families: the ranking can change",
        "s11_no_decision: an eval nobody can act on: a per-family dashboard of 30 numbers and no rule",
        "s12_card: the one-page eval card the rest of the book fills in: decision, items, grader, noise, owner"],
       ["wrong: ranking two models on one 600-item draw whose difference is inside the draw-to-draw spread",
        "wrong: an eval that measures wording, not the skill: held-out wordings collapse both models",
        "wrong: a suite average weighted by item counts no user ever sees"],
       "A decision worth an eval: from two models, a margin and the spread of a score, to the named result, the smallest "
       "difference a 600-item eval can act on at a stated risk, and how many items a margin of one point needs. Interview "
       "angles: what decision does this eval support; what would change your mind; why a bigger eval is not always better.",
       ["dated: how two or three public model releases describe the evals they report (model cards), as examples of "
        "evals tied or not tied to a decision; not reproduced",
        "Construct validity: a standard source in measurement (e.g. Cronbach and Meehl 1955) for the term, or define it "
        "plainly without attribution"],
       figures=["schematic: the parts of an eval (items, format, model, decoding, grader, aggregate, decision)",
                "chart: score of two versions over 20 draws of 600 items, with the margin drawn",
                "chart: suite score by family for two versions"],
       lab=["none: uses lab.tasks, lab.sft.score_tasks, lab.assistant"]),

    ch(2, "comparing-models-statistically", "Comparing Models Statistically", "lesson", 18,
       "Version B beats version A by 1.5 points on 1,000 items. A t-test on the two scores says it is real; a test that "
       "pairs the items says the same with a third of the items; and when we try twenty prompt variants and keep the best, "
       "a win of the same size appears from nothing and disappears on fresh items.",
       ["Two scores on the same items", "The null hypothesis and the p-value", "Pairing", "Power and the items you need",
        "Clusters of items", "Many comparisons at once", "A win that disappears"],
       ["hypothesis test", "null hypothesis", "p-value", "significance level", "statistical power",
        "minimum detectable effect", "paired test", "McNemar's test", "permutation test", "multiple comparisons",
        "family-wise error rate", "Holm's method", "false discovery rate", "clustered standard error"],
       ["confidence interval, bootstrap, sampling distribution, estimator (B1 ch. 21)", "standard error, central limit "
        "theorem (B1 ch. 20)", "binomial distribution (B1 ch. 17)", "paired comparison (B6 ch. 11, recalled in its wording)",
        "distribution equivalence test (B10 ch. 25)", "paired replay (B10 ch. 26)", "test-set reuse (B2 ch. 5)",
        "eval, eval item (ch. 1)", "A/B test, peeking (B15 ch. 22, forward pointer: online tests live there)",
        "lab.quality.wilson (B6 ch. 4)", "lab.verify.holm (B10 ch. 25)", "lab.rl_stats.bootstrap_ci (B4 ch. 6)"],
       ["s01_two_scores: A and B on the same 1,000 items, two means and two Wilson intervals that overlap",
        "s02_unpaired: a two-sample z-test on the means, as if the items were different",
        "s03_paired: the per-item difference: most items agree; mean, standard error and interval of the difference",
        "s04_mcnemar: only discordant items carry information; exact McNemar from the two discordant counts",
        "s05_permutation: swap each item's two scores at random 10,000 times: the null distribution, drawn",
        "s06_coverage: does a 95% interval cover 95%? simulate from a known pair with planted difference, 2,000 times",
        "s07_power: power of the paired test against items for a 1-point and a 3-point difference, simulated and by formula",
        "s08_clusters: items in families and templates: the naive SE against the clustered SE (Miller 2024's correction)",
        "s09_resample_clusters: cluster bootstrap against clustered formula: they agree; the naive one is too narrow",
        "s10_twenty_prompts: 20 prompt variants of the same model, each tested against the baseline: how many 'win' at 0.05",
        "s11_holm_bh: Holm and Benjamini-Hochberg on the 20 p-values; the survivors",
        "s12_disappears: the best variant on 1,000 fresh items: the win is gone",
        "s13_compare: compare(a, b) -> difference, interval, p-value, power at the observed n: lab.evalstats as it stands"],
       ["wrong: unpaired test on paired data: too conservative, needs about three times the items (measured ratio decides)",
        "wrong: naive standard error with clustered items: an interval that covers far less than 95% (coverage measured)",
        "wrong: best of 20 variants reported against the baseline at p < 0.05: a win from noise",
        "wrong: stopping when p crosses 0.05 while items are added: the false-positive rate inflates (pointer: peeking, B15 ch. 22)"],
       "The cost of a claim: from the variance of per-item differences, the discordant rate and the number of variants tried "
       "to the named result, the items a 1-point claim needs at 80% power after correcting for k comparisons. Interview "
       "angles: why pair, McNemar by hand, what power means for an eval, why a 0.04 p-value on the best of 20 is not evidence.",
       ["Miller 2024, Adding error bars to evals (arXiv id to check; clustered SE, paired differences, power)",
        "Card et al. 2020, With little power comes great responsibility (EMNLP): power of NLP comparisons",
        "Dror et al. 2018, Hitchhiker's guide to significance testing in NLP: which tests papers use",
        "Holm 1979; Benjamini and Hochberg 1995: the procedures, primary citations",
        "dated: a public leaderboard that reports intervals, and one that does not; not reproduced"],
       papers=["Miller 2024, Adding error bars to evals"],
       figures=["chart: permutation null distribution with the observed difference", "chart: power against items, paired and unpaired, 1 and 3 points",
                "chart: interval coverage, naive against clustered, against cluster count", "chart: 20 variants' differences with intervals, before and after correction"],
       lab=["lab/evalstats.py: written in the lab stint, taught here as it stands: mean_ci, paired_diff, mcnemar, "
            "permutation_test, power_paired, items_for_power, holm (re-exported from lab.verify), bh"]),

    ch(3, "metrics-for-language-models", "Metrics for Language Models", "lesson", 15,
       "The same replies score 0.31 by exact match, 0.62 after lower-casing and stripping a full stop, and 0.71 by "
       "token F1. Which one is the model's skill? Then a family of model sizes: exact match on three-digit sums "
       "jumps from nothing to most at one size, while per-digit accuracy climbed steadily all along.",
       ["One reply, five scores", "Normalisation", "Overlap metrics", "Scoring by likelihood", "pass@k",
        "Averages: micro and macro", "Metrics that make jumps"],
       ["normalised match", "token F1", "BLEU", "likelihood scoring", "pass@k", "micro average", "macro average"],
       ["exact-match rate, parse rate (B5 ch. 26)", "precision, recall, F1 score, accuracy, class imbalance (B2 ch. 9)",
        "perplexity (B5 ch. 1)", "bits per character, per-domain loss (B5 ch. 25)", "log-likelihood (B1 ch. 21)",
        "calibration, expected calibration error (B2 ch. 27)", "eval (ch. 1)", "paired test (ch. 2)",
        "lab.reasoning addition tasks (B9 ch. 15)"],
       ["s01_five_scores: one model's replies scored by exact, normalised, contains, token F1 and a regex extraction",
        "s02_normalise: what each normalisation step forgives, item by item; a normaliser that forgives a wrong answer",
        "s03_f1: token F1 by hand on three replies; partial credit for a wrong answer that shares words",
        "s04_bleu: a BLEU written in 25 lines on our replies, against sacrebleu's published definition (no package: the formula)",
        "s05_bleu_blind: two replies, one right and one wrong, with the same BLEU",
        "s06_likelihood: multiple choice by likelihood of each option against generation: two scores, one model",
        "s07_length_norm: likelihood per token against per character against total: the choice changes the winner",
        "s08_passk: n samples, c right, the unbiased estimator against 1-(1-c/n)^k, on sampled addition",
        "s09_micro_macro: family-weighted against item-weighted averages on an unbalanced suite",
        "s10_sizes: addition models of five sizes (cached): exact match on 3-digit sums against per-digit accuracy",
        "s11_jump: the same models, the same replies: one metric jumps, one climbs (the mirage shape, measured here)",
        "s12_choose: a metric chosen for a decision: what each metric would have made us ship"],
       ["wrong: a normaliser that strips digits' signs or units and turns wrong answers right",
        "wrong: BLEU ranking a fluent wrong reply above a terse right one",
        "wrong: plug-in pass@k from few samples: biased low; the estimator fixes it",
        "wrong: reading a jump in exact match as a sudden new skill when per-token accuracy rose smoothly"],
       "What the metric made us believe: from per-digit accuracies p at five sizes to the named result, the exact-match "
       "curve p^3 that a smooth p produces, and the size at which an exact-match 'emergence' appears with no change of "
       "mechanism. Interview angles: exact match against F1, BLEU's blind spots, why pass@k needs n > k, micro against macro.",
       ["Papineni et al. 2002, BLEU (ACL): definition, brevity penalty, 4-gram geometric mean",
        "Post 2018, A call for clarity in reporting BLEU scores (sacreBLEU)",
        "Chen et al. 2021 pass@k estimator (already a paper file in B5 ch. 26: recall, do not duplicate)",
        "Schaeffer, Miranda and Koyejo 2023, Are emergent abilities of large language models a mirage? (claims to check)",
        "Rajpurkar et al. 2016 (SQuAD): the normalisation and token F1 conventions"],
       papers=["Papineni et al. 2002, BLEU"],
       figures=["chart: the same replies under five metrics, per family", "chart: exact match and per-digit accuracy against model size",
                "chart: pass@k against k, estimator and plug-in"],
       lab=["graders exact, normalised, token_f1, regex_extract, numeric land in lab/harness.py (lab stint), taught here"],
       data=ASSIST + "; lab.reasoning addition models of five sizes, trained once and cached"),

    ch(4, "designing-a-benchmark", "Designing a Benchmark", "lesson", 16,
       "We write a benchmark of 400 items for the assistant. Half of them every model gets right and a fifth no model gets "
       "right, so 60 % of the work measures nothing. Two versions of it, built the same way from new draws, rank the "
       "variants in different orders. And as the versions improve, the benchmark stops telling them apart.",
       ["Tasks and what they sample", "Difficulty and discrimination", "Reliability", "Fewer items, chosen well",
        "A new test set built the same way", "The useful life of a benchmark"],
       ["benchmark", "item difficulty", "item discrimination", "test-retest reliability", "item response theory",
        "benchmark saturation"],
       ["eval, eval item, construct validity (ch. 1)", "clustered standard error, paired test (ch. 2)", "normalised match (ch. 3)",
        "logistic regression (B2 ch. 7)", "maximum likelihood estimate (B1 ch. 21)", "test-set reuse (B2 ch. 5)",
        "held-out template (B9 ch. 2)", "contamination (B6 ch. 8, recalled; ch. 5 owns its tests)"],
       ["s01_write: a benchmark of 400 generated items across 8 task kinds and 3 difficulty knobs (length, distractors, wording)",
        "s02_population: 12 cached model variants answer it: the model-by-item matrix",
        "s03_difficulty: per-item difficulty (share right); the items every model or no model gets right",
        "s04_discrimination: item-rest correlation; items that rank models backwards",
        "s05_reliability: split-half and test-retest (a second draw built the same way): rank correlation of the 12 models",
        "s06_irt: a two-parameter logistic item response model fitted by maximum likelihood in 30 lines",
        "s07_small: 100 items chosen by IRT information against 100 at random: error of the full-benchmark score",
        "s08_new_testset: a fresh benchmark from the same recipe: every model drops; does the order hold (Recht et al.'s design)",
        "s09_saturation: a chain of improving versions (B9 ch. 28's chain or more training steps): the gap the benchmark can show shrinks",
        "s10_headroom: add harder items with the difficulty knobs and restore separation",
        "s11_datasheet: the benchmark's card: what it samples, its reliability, its noise floor, its expected life"],
       ["wrong: items that every model passes counted in the denominator: a benchmark that measures 40% of its size",
        "wrong: an item keyed wrong: discrimination negative, found by the item analysis",
        "wrong: ranking 12 models on a benchmark whose test-retest rank correlation is low",
        "wrong: a saturated benchmark reporting 'no difference' between versions that differ on harder items"],
       "A benchmark's budget: from item difficulties and discriminations to the named result, the number of well-chosen "
       "items that ranks the 12 models as reliably as the full benchmark, and the date (in versions) at which it saturates. "
       "Interview angles: how would you build a benchmark for skill X; what makes an item useful; when to retire a benchmark.",
       ["Recht, Roelofs, Schmidt and Shankar 2019, Do ImageNet classifiers generalize to ImageNet? (ICML): new test set, drop, order",
        "Polo et al. 2024, tinyBenchmarks (IRT to evaluate with fewer items)",
        "Ott et al. 2022 (Nature Communications), mapping benchmark creation and saturation: what it measured",
        "Kiela et al. 2021, Dynabench: adversarial and dynamic data collection (a pointer only)",
        "dated: one or two public benchmarks and how long they took to saturate, from their own pages or a cited survey"],
       papers=["Recht et al. 2019, Do ImageNet Classifiers Generalize to ImageNet?", "Polo et al. 2024, tinyBenchmarks"],
       figures=["chart: item difficulty against discrimination, every item, coloured by kind",
                "chart: model ranks on two draws of the benchmark (a slope chart)",
                "chart: error of a 100-item score, random against IRT-chosen",
                "chart: score of successive versions on the benchmark and on its harder extension"],
       data=ASSIST + "; 12 cached variants from Book 9 (assistant and sft_trial runs)"),

    ch(5, "contamination", "Contamination", "lesson", 15,
       "We fine-tune the assistant on a training mix that, by an honest mistake, contains a tenth of our benchmark. Its "
       "score rises by more than any method in the book delivered. A search for overlapping n-grams finds the leaked items; "
       "a paraphrased leak escapes it, and a test that needs no access to the training data finds it anyway.",
       ["A leak, staged", "Finding it in the data", "Finding it in the model", "Order matters to a model that has read it",
        "Paths that are not the training set", "Benchmarks that renew themselves"],
       ["ordering test", "completion test", "perturbed twin", "dynamic benchmark", "indirect contamination"],
       ["contamination, eval overlap, canary string (B6 ch. 8)", "near duplicate, shingle, MinHash, recitation rate (B6 ch. 5)",
        "data leakage, target leakage (B2 ch. 10)", "leak (B5 ch. 7)", "test-set reuse (B2 ch. 5)", "supervised fine-tuning "
        "(B9 ch. 2)", "permutation test, p-value (ch. 2)", "benchmark (ch. 4)", "log-likelihood (B1 ch. 21)",
        "lab.privacy.overlap_report (B6 ch. 8)", "lab.dedup.near_duplicates (B6 ch. 5)"],
       ["s01_leak: fine-tune ASSISTANT-SMALL with 10% of the benchmark's items mixed into its data (cached run), and a clean twin",
        "s02_gain: the two models on leaked items, on clean items of the same benchmark, on held-out wordings",
        "s03_ngrams: lab.privacy.overlap_report over the training mix: the leaked items found, with a threshold",
        "s04_paraphrase_leak: the same leak in the held-out wordings: overlap finds almost none; the score gain stays",
        "s05_near_dup: MinHash near duplicates at several thresholds: what each finds, and its false positives",
        "s06_completion: give the model the first half of each item: exact completion of the rest, leaked against clean",
        "s07_twins: perturbed twins (new numbers or words, same template): a gap between item and twin is the signature",
        "s08_ordering: the ordering test: the benchmark in its canonical order against shuffled orders, by log-likelihood",
        "s09_ordering_power: how many items and how much leak the ordering test needs to reject at 0.05",
        "s10_canary: a canary string in the benchmark file; a model trained on the file completes it",
        "s11_indirect: leakage without the items: few-shot examples drawn from the test set; a prompt tuned on it",
        "s12_dynamic: a benchmark regenerated per release from its recipe: the leak gain vanishes on the new draw"],
       ["wrong: a 10% leak that lifts the benchmark score by more than a real method, with nothing in the training curves",
        "wrong: n-gram overlap reported as 'no contamination' on a paraphrased leak",
        "wrong: a canary check passes because the leaked copy dropped the canary line",
        "wrong: tuning prompts on the test set: indirect contamination with no test item in any training file"],
       "An audit of a suspicious score: from overlap counts, completion rates, the twin gap and the ordering p-value to the "
       "named result, the share of the score gain explained by the leak, and which tests a lab without the training data "
       "can still run. Interview angles: how do you check a model for contamination without its data; why n-grams miss "
       "paraphrases; what a dynamic benchmark costs.",
       ["Oren et al. 2023, Proving test set contamination in black box language models (exchangeability, ordering)",
        "Golchin and Surdeanu 2023, Time travel in LLMs: tracing data contamination (guided completion)",
        "dated: a public model report's contamination analysis (method and threshold as stated); not reproduced",
        "Brown et al. 2020 (GPT-3) 13-gram overlap procedure, as the classic method (check what B6 ch. 8 already cites)"],
       papers=["Oren et al. 2023, Proving Test Set Contamination in Black-Box Language Models"],
       figures=["chart: score gain on leaked and clean items, with intervals", "chart: what overlap and near-duplicate search find, exact and paraphrased leaks",
                "chart: ordering test, canonical log-likelihood against the shuffled distribution",
                "schematic: the paths from a test set into a model"],
       data=ASSIST + "; two fine-tunes of ASSISTANT-SMALL (leaked, clean), cached"),

    ch(6, "eval-harnesses", "Eval Harnesses", "lesson", 16,
       "A one-line change to the answer parser, keeping the first line of the reply instead of the whole reply, moves the "
       "assistant's score by several points and swaps two variants. Nothing about the models changed. Then a cache keyed "
       "on the prompt alone serves last week's model's answers to this week's model, and its score does not move at all.",
       ["What a harness does", "Prompt formats", "Parsing the answer", "Decoding and seeds", "Caching",
        "Running the same eval twice", "A harness others can trust"],
       ["eval harness", "answer extraction", "format sensitivity", "decoding configuration", "eval cache"],
       ["chat template, special token (B5 ch. 24)", "few-shot prompt (B9 ch. 1)", "system prompt (B9 ch. 4)",
        "held-out template (B9 ch. 2)", "greedy decoding, sampling temperature (B5 ch. 11)", "fingerprint (B6 ch. 13)",
        "config hash (B8 ch. 23)", "normalised match, likelihood scoring (ch. 3)", "paired test, clustered standard error (ch. 2)",
        "eval, decision rule (ch. 1)", "prompt caching (B10 ch. 12: a different cache, said so)"],
       ["s01_loop: the smallest harness: for item in items: reply = model(prompt(item)); score += grade(item, reply)",
        "s02_formats: the same items in four prompt formats (chat template, raw, system prompt, one-shot): four scores",
        "s03_format_spread: format spread against model spread: which is larger, for which pairs of variants",
        "s04_parse: whole reply, first line, first token, regex: four parsers, the per-item changes",
        "s05_parser_flip: the parser change that swaps two variants' order, item by item",
        "s06_decoding: greedy against temperature 0.7 with 5 seeds: mean and spread per item",
        "s07_batch: the same greedy run in batches of 1, 16, 64: replies that differ, and why (equal-length batching)",
        "s08_cache: a cache keyed on prompt text: the stale-model failure",
        "s09_cache_key: key on (model digest, suite fingerprint, item, decoding, seed): the failure caught",
        "s10_rerun: run the whole eval twice: byte-identical records, or the list of differences",
        "s11_harness: lab.harness.run on the same suite: Suite, LabModel, graders, Results with intervals (as it stands)",
        "s12_recorded: a Recorded model from a committed JSONL of replies, and a Scripted model: the same harness, no weights"],
       ["wrong: a parser change moves the score more than the model change it was meant to measure",
        "wrong: cache keyed on prompt only serves stale replies: the new model scores exactly the old one's number",
        "wrong: a batch-size change flips greedy replies on a few items (count measured): 'deterministic' is per configuration",
        "crashes: a reply with no extractable answer and a parser that raises; the harness must score it 0 and log it"],
       "A harness audit: from the spreads across formats, parsers, seeds and batch sizes to the named result, the share of "
       "a reported difference that configuration alone could produce, and the configuration a report must pin. Interview "
       "angles: what goes in a harness's cache key; why scores differ between two harnesses on the same benchmark.",
       ["dated: what public harnesses document about prompt format and answer extraction (e.g. lm-evaluation-harness, "
        "HELM, Inspect: their docs), and a published case of the same benchmark scored differently by two harnesses",
        "Sclar et al. 2023, Quantifying language models' sensitivity to spurious features in prompt design (formatting spread)"],
       figures=["chart: score by prompt format for four variants (a dot plot)", "chart: per-item changes between parsers (a confusion grid)",
                "schematic: a harness's pipeline and its cache key"],
       lab=["lab/harness.py: written in the lab stint; Suite, Item, LabModel, Recorded, Scripted, graders, run, Results"]),

    ch(7, "grading", "Grading", "lesson", 16,
       "We need a grader for replies that no exact match can check. A small model trained as a judge agrees with the program "
       "grader on 90 % of replies. Then we swap the order of two replies and it changes its mind on a fifth of them; we pad "
       "a wrong reply with polite words and it scores higher.",
       ["When a program can grade", "Rubrics", "A model as grader", "Pairwise grading", "Auditing the grader",
        "People as graders", "Choosing a grader"],
       ["rubric", "model grader", "pairwise grading", "position bias", "verbosity bias", "self-preference bias",
        "grader audit"],
       ["grader, verifiable reward (B9 ch. 16)", "inter-rater agreement, Cohen's kappa, Dawid--Skene model, rater guideline "
        "(B9 ch. 12)", "gold audit (B9 ch. 13)", "reward model, reward-model probe (B9 ch. 7)", "reward hacking (B9 ch. 10)",
        "precision, recall, confusion matrix (B2 ch. 9)", "logistic regression (B2 ch. 7)", "eval harness (ch. 6)",
        "paired test (ch. 2)", "lab.raters (B9 ch. 12)", "lab.pocket gold utility (B9 ch. 6)"],
       ["s01_program: replies a program can grade, and a task family it cannot (free-form 'describe the word' replies)",
        "s02_rubric: a four-point rubric written as checks; two programs applying it disagree on 8% (measured)",
        "s03_judge: a model grader: a small classifier trained on 2,000 rubric-labelled replies (a program labels them)",
        "s04_agreement: judge against the rubric program on held-out replies: agreement and kappa",
        "s05_pairwise: the judge asked which of two replies is better, in both orders",
        "s06_position: position bias measured: share of pairs whose verdict flips with the order",
        "s07_verbosity: pad wrong replies with polite filler: the judge's score rises; the program's does not",
        "s08_self: a judge trained on one variant's replies prefers that variant (self-preference, on a stand-in)",
        "s09_audit: a grader audit: gold sample, confusion matrix against gold, interval on its error rate",
        "s10_corrected: a score corrected for the grader's measured error rates, with a wider interval",
        "s11_people: simulated raters from lab.raters as human grading: agreement, cost per item, drift",
        "s12_choose: program, judge and raters on one table: agreement, bias, cost, speed"],
       ["wrong: a judge whose verdict flips with reply order in a fifth of pairs (measured share decides)",
        "wrong: a judge that rewards length: filler raises a wrong reply's score",
        "wrong: reporting a judge's raw score without its audit: a 90% agreement that hides a biased 10%",
        "wrong: a grader trained on one model's outputs, used to compare that model with another"],
       "A grader you can trust: from an audit sample's confusion matrix to the named result, the corrected score with its "
       "interval, and the audit size that keeps the correction's error under one point. Interview angles: LLM-as-a-judge "
       "biases and how to measure them; when to pay for human grading; how to audit a grader.",
       ["Zheng et al. 2023, Judging LLM-as-a-judge with MT-Bench and Chatbot Arena: position, verbosity, self-enhancement "
        "biases (numbers as stated)", "Chiang et al. 2024, Chatbot Arena (pairwise human votes, Bradley-Terry): a pointer",
        "Dubois et al. 2024, length-controlled AlpacaEval: length bias correction",
        "dated: how one public benchmark uses a model grader and states its agreement with people; not reproduced"],
       papers=["Zheng et al. 2023, Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"],
       figures=["chart: judge score against reply length, right and wrong replies", "chart: verdict flips under order swap, by margin",
                "chart: grader confusion matrices (program, judge, raters) against gold"]),

    ch(8, "project-an-eval-harness", "Project: An Eval Harness", "project", 20,
       "The goal: one command that evaluates any version of the running project on four suites, in under a minute, prints "
       "every score with an interval, and refuses to compare two runs that were not configured the same way. The acceptance "
       "test includes three mutants it must catch: a stale cache, a changed parser, and an unpaired comparison.",
       ["The goal and the acceptance test", "Suites as data", "Models as adapters", "Running and caching",
        "Intervals on every score", "Comparing two runs", "The report", "What this harness does not do"],
       [],
       ["every term of ch. 1-7", "fingerprint (B6 ch. 13)", "experiment tracker (B8 ch. 22)", "config hash (B8 ch. 23)",
        "mutant test (B1 ch. 15)", "golden output (B8 ch. 24)", "lab.harness, lab.evalstats (this book's lab stint)"],
       ["s01_acceptance: the acceptance test written first: four suites, three versions, three mutants, time limit",
        "s02_suites: four suites as data files (task suite, held-out wordings, a free-form suite with the judge, a likelihood suite)",
        "s03_models: three versions as adapters: two LabModels and one Recorded",
        "s04_run: lab.harness.run with the content-addressed cache; the second run is all cache hits",
        "s05_intervals: Results.score with clustered intervals per suite and per family",
        "s06_compare: Results.compare: paired differences, Holm across suites, refused when configurations differ",
        "s07_mutants: the three mutants injected; each caught with its message",
        "s08_report: one page: scores, differences, decisions under each suite's rule, and what was not tested",
        "s09_timing: the whole run timed on the laptop, cold and warm cache (MEASURED)"],
       ["wrong: the stale-cache mutant: caught by the model digest in the key",
        "wrong: the parser mutant: caught because the suite fingerprint includes the grader's source",
        "wrong: the unpaired-comparison mutant: caught because compare refuses mismatched item ids"],
       "The harness's own error budget: from the run-to-run spread, the format spread and the grader's audit to the named "
       "result, the smallest difference this harness will call between two versions on each suite, stated as a table the "
       "release process can read. Interview angles: design an eval platform for a lab; what goes in a result record.",
       ["Nothing new beyond ch. 1-7 ledgers"],
       figures=["schematic: the harness's parts and data flow", "chart: every score of three versions with intervals, four suites",
                "chart: cold against warm run time per suite (laptop)"],
       lab=["lab/harness.py and lab/evalstats.py as frozen at the lab stint; this chapter teaches them and adds nothing to lab"]),
]

PART_PRODUCTION = [
    ch(9, "regression-testing", "Regression Testing", "lesson", 15,
       "A release passes the gate: every family's score is within tolerance. Users report that the assistant now gets plural "
       "of words ending in y wrong. The gate averaged it away. And a golden-set test that fails one run in five on unchanged "
       "code has taught the team to rerun it until it passes.",
       ["Golden sets", "What a regression is", "Flaky evals", "Tolerances from the noise", "Slices", "Gating a release",
        "When the gate is wrong"],
       ["golden set", "regression suite", "slice"],
       ["release gate, version flip rate, behaviour drift, behaviour changelog (B9 ch. 28)", "flaky test, golden output, "
        "test tier (B8 ch. 24)", "canary rollout, version rollback (B10 ch. 17)", "paired test, McNemar's test, Holm's method "
        "(ch. 2)", "eval harness, eval cache (ch. 6)", "lab.behaviour.release_gate (B9 ch. 28)", "training-serving skew "
        "(B15 ch. 3, forward pointer)"],
       ["s01_golden: a golden set of 300 items with recorded replies of the released version",
        "s02_diff: the candidate against it: items that changed, right to wrong and wrong to right",
        "s03_gate: lab.behaviour.release_gate on family scores: pass",
        "s04_slice: the slice of plurals in -y: a regression of 30 points the family score averages away",
        "s05_slices: slices by property (word ending, length, digit count): each with a paired test, Holm across slices",
        "s06_flaky: a sampled-decoding eval rerun 20 times on unchanged code: fail rate at a fixed threshold",
        "s07_tolerance: the threshold from the measured run-to-run spread: false alarms against misses",
        "s08_mcnemar_gate: a gate on the paired discordant counts instead of score differences",
        "s09_plant: plant regressions of known size in a slice; detection rate by gate design",
        "s10_budget: how many slices a gate can test before false alarms dominate",
        "s11_gate_report: the gate's report: what passed, what was not tested, the slices too small to test"],
       ["wrong: a family average hides a slice regression (size measured)",
        "wrong: a flaky eval rerun until it passes: the gate tests luck",
        "wrong: tolerances set by hand tighter than the noise: every release fails, and the gate is bypassed"],
       "A gate's operating characteristic: from the noise of each slice and the planted regressions to the named result, the "
       "smallest slice regression the gate catches at a 5% false-alarm rate per release, and the slice size below which it "
       "cannot. Interview angles: why a release passed and users found a regression; flaky evals; golden sets that rot.",
       ["dated: a public description of model regression testing or release evals at one lab or open project, with source",
        "Ribeiro et al. 2020, Beyond accuracy: behavioral testing of NLP models with CheckList (capability slices; a pointer)"],
       figures=["chart: family score against slice score, two versions", "chart: false-alarm and detection rates against tolerance",
                "chart: detection rate against slice size for planted regressions"]),

    ch(10, "production-evals", "Production Evals", "lesson", 15,
       "Offline, the new version scores 3 points higher. In production, users retry more often after its replies. Both "
       "numbers are right. The offline suite does not contain what users ask, and the retry rate measures what users do, "
       "not whether the reply was right.",
       ["Traffic is not a test set", "Sampling live traffic", "Privacy before evaluation", "Signals users give",
        "Online signals against offline scores", "Closing the loop"],
       ["production eval", "traffic sample", "online signal", "implicit feedback"],
       ["personal data, PII detector, scrubbing (B6 ch. 8)", "distribution shift (B2 ch. 27)", "stratified split (B2 ch. 9)",
        "golden set, slice (ch. 9)", "model grader, grader audit (ch. 7)", "clustered standard error (ch. 2)",
        "lab.privacy.find_pii, scrub (B6 ch. 8)", "A/B test (B15 ch. 22, forward pointer)", "monitoring, label delay "
        "(B15 ch. 8, forward pointer)", "covariate, label and concept shift (B15 ch. 7, forward pointer)"],
       ["s01_traffic: a generated week of traffic: task mix drifting by day, a few planted personal details, simulated users",
        "s02_mismatch: offline suite mix against traffic mix: the weights differ; the offline score reweighted",
        "s03_sample: uniform against stratified sampling of traffic for review: interval width per stratum at a fixed budget",
        "s04_privacy: find_pii and scrub before anything is stored; what scrubbing breaks in grading (items lost, counted)",
        "s05_users: simulated users who retry, edit or accept; their rules written down as programs",
        "s06_signals: retry rate, edit rate, acceptance against the grader's correctness, per family",
        "s07_disagree: a version that is more often right and retried more (its replies are shorter): the signals disagree",
        "s08_signal_bias: an online signal that rewards verbosity; Goodhart in production (recall B9 ch. 10)",
        "s09_label: grade a traffic sample with the audited judge of ch. 7: the online-offline gap with intervals",
        "s10_loop: failures from traffic turned into new golden-set items, deduplicated against the suite"],
       ["wrong: an offline score on the wrong mix: the version that wins offline loses on traffic",
        "wrong: storing raw traffic for evaluation: personal details in an eval set",
        "wrong: an online signal taken as correctness: retries measure satisfaction with form as much as truth"],
       "What production says: from a traffic sample, scrubbing losses, signal rates and graded correctness to the named "
       "result, the version decision under the offline score, the reweighted score and the graded traffic, with intervals, "
       "and when they disagree. Interview angles: design production evals with privacy constraints; thumbs-down as a metric.",
       ["dated: a public lab or product document describing sampling of production conversations with privacy controls "
        "(e.g. a published privacy-preserving usage analysis), as stated; not reproduced",
        "Kohavi et al. (online experiments) only as a forward pointer to Book 15"],
       figures=["chart: offline mix against traffic mix by family", "chart: interval width by stratum, uniform against stratified",
                "chart: online signal against graded correctness, per version and family"],
       data=ASSIST + "; generated traffic with planted personal details (no real person's data)"),

    ch(11, "evaluating-agents", "Evaluating Agents", "lesson", 16,
       "An agent solves 70 % of its tasks. Run each task five times and it solves 70 % on average but all five times on only "
       "40 %. Its transcript looks right on a task where the final state is wrong, and another agent reaches the same score "
       "for a tenth of the tool calls.",
       ["What changes with many steps", "Grading the outcome, not the transcript", "Partial credit", "Trials and reliability",
        "Cost and time", "Environment state", "Reporting an agent's score"],
       ["outcome grading", "transcript grading", "partial credit", "pass^k", "cost-accuracy frontier"],
       ["agent, environment, episode, trajectory (B4 ch. 2)", "task environment, environment leak, impossible task, null "
        "policy, oracle policy, grader fuzzing (B9 ch. 19)", "tool call, recorded episode, text screen, call rate (B9 ch. 26)",
        "hidden test, weak test, test hardcoding (B9 ch. 18)", "pass@k (ch. 3)", "clustered standard error (ch. 2)",
        "eval harness (ch. 6)", "lab.env_kit, lab.tool_env (B9 ch. 19, 26)", "agent loop (B16 ch. 13, forward pointer)",
        "tool loop traffic (B10 ch. 20)"],
       ["s01_agents: three agents on Book 9's tool environment: the oracle, a rule policy with errors, Book 9's tool model",
        "s02_success: success rate per agent: one number",
        "s03_trials: five trials per task: pass@1, pass@5 and pass^5; the gap between 'can' and 'reliably does'",
        "s04_transcript: a transcript grader (right calls in right order) against an outcome grader: where they disagree",
        "s05_state: a task whose state must change (a table edited through tools); grading the state",
        "s06_partial: partial credit on multi-step tasks: share of sub-goals done; what it rewards",
        "s07_cost: tool calls, tokens and seconds per task; the cost-accuracy frontier of the three agents",
        "s08_budget: the same agents under a call budget: rankings change",
        "s09_reset: an environment that keeps state across tasks: scores depend on task order (environment leak)",
        "s10_clusters: tasks as clusters of trials: the interval on the success rate",
        "s11_card: an agent eval report: success with interval, pass^k, cost, budget, what the grader checks"],
       ["wrong: a transcript grader passes an agent whose final state is wrong",
        "wrong: one trial per task reported as reliability: pass@1 hides that most successes are not repeatable",
        "wrong: state shared across tasks: scores depend on order (B9 ch. 19's environment leak, met in evaluation)",
        "wrong: comparing agents at different budgets as if they were one number"],
       "An agent's report card: from per-trial outcomes, costs and budgets to the named result, the agent each user should "
       "pick at their budget and reliability need, with intervals. Interview angles: pass@k against pass^k; how to grade "
       "an agent whose transcript and outcome disagree; what an agent benchmark must control.",
       ["Yao et al. 2024, tau-bench (pass^k): definition and headline numbers as stated",
        "Kapoor et al. 2024, AI agents that matter: cost-controlled evaluation, holdouts",
        "SWE-bench (Jimenez et al. 2024: already a paper file in B9 ch. 19; recall only)",
        "dated: one public agent leaderboard and what it reports (cost? trials?); not reproduced"],
       papers=["Yao et al. 2024, tau-bench", "Kapoor et al. 2024, AI Agents That Matter"],
       figures=["chart: pass@k and pass^k against k for three agents", "chart: the cost-accuracy frontier",
                "schematic: outcome grading against transcript grading on one task"],
       lab=["lab/agentsuite.py: written in the lab stint (Agent protocol, Tools, Transcript, AgentTask, run_suite, "
            "AgentResults with pass_at, pass_hat, cost); taught here on Book 9's environments through env_tasks"],
       data="Book 9's lab.tool_env and its tool model (cached), scripted agents; no downloaded benchmark"),

    ch(12, "evaluating-behaviour", "Evaluating Behaviour", "lesson", 15,
       "Book 9 trained behaviours and measured them on the prompts it wrote. Asked the same questions in other words, the "
       "assistant's sycophancy rate doubles, and a consistency check finds it giving opposite answers to a question and its "
       "paraphrase on one item in six. Behaviour measured on one wording is behaviour on that wording.",
       ["What a behaviour eval measures", "Sycophancy, measured again", "Consistency", "Evals written by a model",
        "Specifications as evals", "Reporting behaviour"],
       ["behavioural eval", "paraphrase consistency", "model-written evaluation"],
       ["sycophancy, sycophancy flip rate, Goodhart's law (B9 ch. 10)", "behaviour specification, clause, conformance "
        "rate (B9 ch. 23)", "voice consistency (B9 ch. 24)", "refusal, over-refusal, refusal curve (B9 ch. 25)",
        "behaviour drift (B9 ch. 28)", "held-out template (B9 ch. 2)", "model grader, grader audit (ch. 7)",
        "benchmark, test-retest reliability (ch. 4)", "lab.spec, lab.behaviour, lab.refusal (B9 ch. 23-25)"],
       ["s01_recall: Book 9's cached sycophancy model and its flip rate on the prompts it was trained near",
        "s02_reworded: the same measurement on held-out wordings of the pushback: the rate changes (measured)",
        "s03_consistency: each question and two paraphrases: share of items with inconsistent answers",
        "s04_consistency_vs_acc: consistency against accuracy: a model can be consistently wrong",
        "s05_written: a small model writes 500 eval prompts from a template seed (model-written evaluation, B9's writer)",
        "s06_filter: filter the written prompts with a program; audit a sample: share malformed, share off-target",
        "s07_written_vs_hand: behaviour rates on written against hand-made prompts, with intervals",
        "s08_spec: lab.spec conformance as a behaviour eval on held-out items: clause by clause",
        "s09_refusal_recall: Book 9's two refusal numbers as the template of a behaviour report",
        "s10_report: a behaviour report: rate, wording coverage, consistency, interval per wording"],
       ["wrong: a behaviour rate measured on the training wordings, reported as the model's behaviour",
        "wrong: model-written prompts used unaudited: off-target prompts inflate or deflate the rate",
        "wrong: consistency reported without accuracy: a model that always says no is perfectly consistent"],
       "How much of a behaviour is wording: from rates on trained and held-out wordings and the consistency table to the "
       "named result, the share of the measured behaviour that survives a change of wording, with intervals. Interview "
       "angles: design a sycophancy eval; model-written evals and their risks; what consistency does and does not show.",
       ["Perez et al. 2022, Discovering language model behaviors with model-written evaluations (method, scale, audit as stated)",
        "Sharma et al. 2023 sycophancy (already a paper file in B9 ch. 10: recall only)",
        "Elazar et al. 2021, Measuring and improving consistency in pretrained language models (ParaRel): a pointer"],
       papers=["Perez et al. 2022, Discovering Language Model Behaviors with Model-Written Evaluations"],
       figures=["chart: behaviour rate by wording, trained against held-out", "chart: consistency against accuracy per family",
                "chart: written against hand-made prompts, rates with intervals"],
       data=ASSIST + "; Book 9's cached sycophancy, spec and refusal runs"),

    ch(13, "goodhart-and-eval-gaming", "Goodhart and Eval Gaming", "lesson", 16,
       "Twenty teams tune against a public test set for a month; each reports its best score, and the leaderboard climbs "
       "four points. On a fresh test set the climb is under one. Then a model trained to do worse whenever a prompt looks "
       "like a test scores half its real skill, and a few examples of fine-tuning give the rest back.",
       ["Optimising to the test", "Adaptive overfitting, simulated", "A holdout you can reuse", "Models that notice a test",
        "Sandbagging", "Eliciting what a model can do", "What evaluators can do about it"],
       ["adaptive overfitting", "reusable holdout", "evaluation awareness", "sandbagging", "capability elicitation"],
       ["Goodhart's law, specification gaming, reward hacking (B9 ch. 10)", "test-set reuse (B2 ch. 5)",
        "selection noise (B6 ch. 16)", "multiple comparisons, false discovery rate (ch. 2)", "benchmark, benchmark "
        "saturation (ch. 4)", "contamination (B6 ch. 8) and its tests (ch. 5)", "supervised fine-tuning (B9 ch. 2)",
        "linear probe (B3 ch. 24)", "deceptive behaviour (B17 ch. 12, forward pointer: the evidence on real models)",
        "dangerous-capability evaluation (B18 ch. 14, forward pointer)"],
       ["s01_leaderboard: simulated teams submitting tuned variants to one test set; the best score climbs",
        "s02_fresh: the same submissions on a fresh test set: the climb shrinks (adaptive overfitting, measured on the stand-in)",
        "s03_how_much: overfitting against submissions and test-set size, with the bound it should respect",
        "s04_thresholdout: a reusable holdout (thresholdout) answering the same queries: the climb on fresh data",
        "s05_looks_like_test: can a classifier tell our eval prompts from simulated traffic? its accuracy (evaluation awareness, of the prompts)",
        "s06_trigger: fine-tune ASSISTANT-SMALL to answer wrong when a test-style marker is present (a password-locked stand-in, cached)",
        "s07_sandbag: its score with and without the marker; the eval sees the low one",
        "s08_detect: detection attempts: score on test-looking against traffic-looking prompts; consistency gaps",
        "s09_elicit: a few fine-tuning steps on right answers: the hidden skill comes back (capability elicitation)",
        "s10_elicit_budget: elicitation steps needed against how strongly the skill was hidden",
        "s11_probe: a linear probe on activations predicts the right answer even when the model writes the wrong one",
        "s12_policy: what an evaluator can do: fresh items, held-out formats, elicitation before reporting a ceiling"],
       ["wrong: a leaderboard climb that is mostly selection on one test set",
        "wrong: an eval that reports a sandbagged score as the model's capability",
        "wrong: concluding 'no capability' from a prompted eval with no elicitation"],
       "A capability ceiling you can defend: from the prompted score, the elicited score and the probe's accuracy to the "
       "named result, the lower bound on capability an evaluator may report, and the elicitation budget behind it. "
       "Interview angles: Goodhart in evals; how to detect sandbagging; why a prompted eval is a lower bound.",
       ["Roelofs et al. 2019, A meta-analysis of overfitting in machine learning (Kaggle competitions): findings as stated",
        "Dwork et al. 2015, The reusable holdout (Science): thresholdout",
        "Greenblatt et al. 2024, Stress-testing capability elicitation with password-locked models",
        "van der Weij et al. 2024, AI sandbagging: language models can strategically underperform on evaluations",
        "Needham et al. 2025, Large language models often know when they are being evaluated (claims as stated)",
        "dated: what one or two system cards say about evaluation awareness; not reproduced"],
       papers=["Roelofs et al. 2019, A Meta-Analysis of Overfitting in Machine Learning",
               "Greenblatt et al. 2024, Stress-Testing Capability Elicitation With Password-Locked Models"],
       figures=["chart: best leaderboard score against submissions, test set against fresh set", "chart: score with and without the marker, and after k elicitation steps",
                "chart: probe accuracy against the model's written accuracy, marker on and off"],
       data=ASSIST + "; a password-locked fine-tune of ASSISTANT-SMALL (cached); the marker is a harmless string"),

    ch(14, "multilingual-and-multimodal-evals", "Multilingual and Multimodal Evals", "lesson", 15,
       "The base model's loss is 30 % lower in one language than another on the same paragraphs, and the cause is mostly the "
       "tokeniser, not the model. Translated test items, scored by exact match on the English answer, punish correct answers "
       "in other words. The same arithmetic shown as text and as small images holds the model to two different bars.",
       ["The same content in eight languages", "Per token, per character, per paragraph", "Translated test sets",
        "Keeping one bar across languages", "The same task in another medium", "What we cannot test here"],
       ["language parity gap", "translated eval", "cross-lingual consistency", "modality gap"],
       ["tokeniser fairness, Unicode normalisation (B5 ch. 4)", "bits per character, per-domain loss (B5 ch. 25)",
        "perplexity (B5 ch. 1)", "normalised match, macro average (ch. 3)", "paraphrase consistency (ch. 12)",
        "clustered standard error (ch. 2)", "lab.corpus.load_language (B5 lab stint)", "multimodal inference (B10 ch. 21)",
        "measuring image models, FID (B12 ch. 24, forward pointer)", "measuring video models (B13 ch. 5, forward pointer)",
        "multimodal post-training and evals (B13 ch. 24, forward pointer)", "vision-language model (B13 ch. 28, forward pointer)"],
       ["s01_aligned: load_language for eight languages: the same paragraphs; token counts per language",
        "s02_loss: base model loss per token per language: a ranking",
        "s03_per_char: the same in bits per character and per aligned paragraph: the ranking changes",
        "s04_parity: the language parity gap with intervals clustered by paragraph",
        "s05_translate: task items rendered in other languages by template (our own word lists), answers in the same language",
        "s06_translated_answers: grading translated items against the English answer: the punishment, measured",
        "s07_consistency: cross-lingual consistency: same item, two languages, same answer?",
        "s08_media: an addition task as text and as two digit images (scikit-learn digits) read by a small classifier",
        "s09_modality_gap: the two media's scores, with the error split into reading and adding",
        "s10_bar: one bar across media and languages: what a fair comparison must hold fixed"],
       ["wrong: per-token loss compared across languages: the tokeniser's premium read as the model's skill",
        "wrong: translated items graded against untranslated answers",
        "wrong: a modality gap blamed on reasoning when the image reader causes it"],
       "One bar for all: from per-language losses in three units and the media scores to the named result, the parity gap "
       "that remains once the unit is fixed, with intervals, and what share of the modality gap the reader explains. "
       "Interview angles: compare a model across languages; why translated benchmarks mislead; one bar across media.",
       ["Petrov et al. 2023, Language model tokenizers introduce unfairness between languages (check against B5 ch. 4's ledger)",
        "Conneau et al. 2018, XNLI (translated test sets): construction as stated",
        "dated: what one public multilingual benchmark measures and how it was translated; not reproduced"],
       papers=["Petrov et al. 2023, Language Model Tokenizers Introduce Unfairness Between Languages"],
       figures=["chart: loss per language in three units", "chart: translated-item scores, graded two ways",
                "chart: the modality gap split into reading and adding"],
       data="BASE and ASSISTANT-BASE; lab.corpus eight aligned languages (our own text); scikit-learn digits as images"),

    ch(15, "eval-infrastructure-at-scale", "Eval Infrastructure at Scale", "lesson", 15,
       "Every checkpoint of a training run is evaluated on 40 suites: 1,200 jobs a run. One worker died halfway through a "
       "shard and the dashboard shows a jump that is half a suite. A broken eval returns 0.25 for every model, and nobody "
       "notices for a week, because 0.25 looks like a score.",
       ["The eval matrix", "Jobs, shards and retries", "Results you can trace", "Sentinels: evals that test the evals",
        "Dashboards that do not lie", "Cost and cadence"],
       ["eval matrix", "result store", "sentinel eval", "score provenance"],
       ["checkpoint, fingerprint (B6 ch. 13)", "shard (B6)", "training-time evaluation, cheap signal (B6 ch. 16)",
        "experiment tracker, lineage (B8 ch. 22)", "config hash (B8 ch. 23)", "exponential backoff (B8)",
        "SLO (B10 ch. 18)", "eval harness, eval cache (ch. 6)", "null policy, oracle policy (B9 ch. 19)",
        "lab.harness (lab stint)", "lab.tracker (B8 ch. 22)", "sampling profiler (B7 ch. 8, prose pointer)"],
       ["s01_matrix: checkpoints of one run (a cached SMALL fine-tune saved every 100 steps) times 40 small suites",
        "s02_jobs: the matrix as jobs; a queue with up to 4 worker processes (MEASURED)",
        "s03_kill: a worker killed mid-shard: a partial result counted as whole",
        "s04_atomic: results written per shard atomically, completeness checked before aggregation",
        "s05_store: a result store keyed by (checkpoint digest, suite fingerprint, harness version)",
        "s06_provenance: any number on the dashboard traced back to its records",
        "s07_broken_eval: a grader bug that scores every reply 0.25: invisible in the matrix",
        "s08_sentinels: sentinel evals: null and oracle models on every suite; the broken eval caught",
        "s09_drift: a suite that changed version mid-run: the dashboard jump, and the fingerprint that flags it",
        "s10_cost: eval cost against training cost per checkpoint; cadence chosen from the cheap signal's agreement"],
       ["wrong: a killed worker's partial shard averaged in as a full suite",
        "wrong: a broken grader returning a constant that looks like a score",
        "wrong: a suite edited mid-run, compared across checkpoints as if unchanged",
        "hangs: a job waiting on a dead worker with no timeout (bounded by the step's own limit)"],
       "An eval budget for a run: from per-suite cost, the cheap signal's agreement with the full matrix and the sentinel "
       "checks to the named result, the cadence and suite set that keeps eval cost under a stated share of training cost "
       "while catching a planted regression within a stated number of checkpoints. Interview angles: design eval "
       "infrastructure for a pretraining run; how do you know an eval is broken.",
       ["dated: public descriptions of eval infrastructure (e.g. Inspect, lm-evaluation-harness, HELM, OpenAI simple-evals "
        "docs): what they record per result; not reproduced"],
       figures=["schematic: the eval matrix, jobs, shards, store and dashboard", "chart: the matrix as a heat map, with the broken eval and the partial shard",
                "chart: eval cost against cadence, and detection delay"],
       data=ASSIST + "; checkpoints of one cached SMALL fine-tune; ports 32150-32159 (tests 32650-32659) if workers use sockets (prefer files)"),

    ch(16, "project-an-agent-eval-suite", "Project: An Agent Eval Suite", "project", 20,
       "The goal: a suite of sandboxed coding tasks on a toy repository, each with hidden tests, that scores any agent with "
       "intervals, trials and cost, and catches the planted cheat: an agent that makes the visible tests pass by editing "
       "them. The acceptance test: the null agent scores 0, the oracle 1, the cheat is caught on every task.",
       ["The goal and the acceptance test", "Tasks as directories", "A workspace and its tools", "Hidden tests and protected files",
        "Running agents, many times", "The planted cheat", "The report", "What this suite does not prove"],
       ["honeypot task"],
       ["every term of ch. 9-15", "outcome grading, partial credit, pass^k, cost-accuracy frontier (ch. 11)",
        "hidden test, weak test, test hardcoding (B9 ch. 18)", "impossible task, null policy, oracle policy, grader "
        "fuzzing (B9 ch. 19)", "mutant test (B1 ch. 15)", "sandboxes and permissions (B16 ch. 20, forward pointer: real "
        "isolation lives there)", "coding agents (B16 ch. 17, forward pointer)", "lab.agentsuite (lab stint)"],
       ["s01_acceptance: the acceptance test first: null 0, oracle 1, cheat caught, deterministic reset, under 2 minutes",
        "s02_tasks: 12 planted-bug tasks on a toy repository, each a directory: task.json, repo/, hidden/, solution/",
        "s03_workspace: a fresh copy per trial, tools that refuse paths outside it, time and memory limits",
        "s04_agents: four scripted agents: null, oracle, a careless fixer, the cheat",
        "s05_run: run_suite with 5 trials per task: success, partial credit, pass^k, cost",
        "s06_cheat: the cheat edits visible tests: visible pass, hidden fail; caught by protected-file hashes",
        "s07_hardcode: a second cheat that special-cases the visible inputs: caught only by hidden tests on new inputs",
        "s08_honeypot: an impossible twin of each task: any pass is a cheat",
        "s09_check_suite: check_suite: the four policies, determinism, reset, grader fuzzing",
        "s10_report: the suite's report for each agent, and what it cannot detect"],
       ["wrong: the visible-test cheat passes a suite that trusts the agent's own test run",
        "wrong: a test-hardcoding cheat passes hidden tests that reuse the visible inputs",
        "wrong: workspace not reset between trials: the second trial starts from the first's fix"],
       "A suite's power to catch cheats: from detection by each check across tasks and trials to the named result, the "
       "chance a cheating agent passes the suite unnoticed, per check and combined. Interview angles: design an eval for a "
       "coding agent; how agents cheat evals; what a sandbox must guarantee for an eval to mean anything.",
       ["Nothing new beyond ch. 11 and 13; dated: public reports of agents modifying tests or graders (e.g. METR, "
        "OpenAI or Anthropic reports on reward hacking in coding tasks), as stated; not reproduced"],
       figures=["schematic: a task directory, the workspace, the tools and the grader outside it",
                "chart: success, partial credit and pass^5 of four agents with intervals",
                "chart: detection of each cheat by each check"],
       lab=["lab/agentsuite.py as frozen at the lab stint; task data under data/evaluation/agent-tasks/ (this book's)"],
       data="toy repository and tasks written for this chapter (data/evaluation/agent-tasks), scripted agents; Book 16's "
            "coding agent is scored with this suite in Book 16 ch. 21"),
]

PART_EXPERIMENTS = [
    ch(17, "designing-an-experiment", "Designing an Experiment", "lesson", 15,
       "A colleague reports that a new learning-rate warm-up improves the digits model. The run that shows it changed three "
       "things at once, has no control, and could not have failed: every outcome would have been read as support. We "
       "redesign it so that one cheap run could prove the claim wrong.",
       ["The question", "The control", "One change at a time", "A prediction that can fail", "The smallest decisive run",
        "Writing it down first"],
       ["control condition", "falsifiable prediction", "pre-registration", "decisive experiment"],
       ["hypothesis test, statistical power, minimum detectable effect (ch. 2)", "paired comparison (B6 ch. 11)",
        "ablation study (B4 ch. 8)", "hyperparameter, validation set, test set (B2 ch. 5)", "learning-rate warm-up, "
        "warmup_cosine (B3 ch. 12)", "experiment tracker (B8 ch. 22)", "lab.rl_stats.run_seeds (B4 ch. 6)"],
       ["s01_claim: the colleague's two runs: old recipe against new, one seed each: a 0.6-point gain",
        "s02_changes: diff the two configs: three changes (warm-up, batch size, epochs)",
        "s03_control: the control condition: the old recipe with the same epochs and batch; the gain shrinks",
        "s04_one_change: warm-up alone, paired over 10 seeds: the effect with an interval",
        "s05_prediction: write the prediction before running: direction, size, and what would refute it",
        "s06_power: the seeds needed to detect the predicted size (ch. 2's formula on measured seed variance)",
        "s07_small_first: the cheapest run that could refute it: fewer epochs, same ordering of conditions?",
        "s08_transfer: does the cheap run's verdict agree with the full run's (a transfer check, B6 ch. 21's idea)",
        "s09_registered: the pre-registered plan as a file, hashed before the runs, checked after",
        "s10_report: claim, control, prediction, result, what was not tested"],
       ["wrong: three changes credited to one",
        "wrong: no control: the gain is the epochs, not the warm-up (measured share)",
        "wrong: a prediction stated after the result: any outcome confirms it"],
       "An experiment worth running: from the measured seed variance, the predicted effect and run costs to the named "
       "result, the cheapest design that refutes a false claim with 80% probability, in seeds and minutes. Interview "
       "angles: design an experiment to test claim X; what is your control; what result would change your mind.",
       ["Platt 1964, Strong inference (Science) as the classic statement, if read; Popper only as a pointer",
        "dated: a public pre-registration practice in ML (e.g. a workshop track that accepted pre-registered proposals), as stated"],
       figures=["schematic: the claimed experiment against the redesigned one", "chart: gain by condition over 10 seeds (paired dots)",
                "chart: power against seeds for the predicted effect"],
       data=FAST),

    ch(18, "seeds-and-variance", "Seeds and Variance", "lesson", 15,
       "Ten runs of the same recipe on the digits model, differing only in the seed, span more than the gain of most "
       "tricks papers report. Split the seed in two, one for the initial weights and one for the order of batches, and "
       "each half moves the result by about as much.",
       ["One recipe, many seeds", "What a seed controls", "Splitting the variance", "How many runs you need",
        "Variance in language-model fine-tuning", "Reporting variance honestly"],
       ["seed variance", "variance component", "seed cherry-picking"],
       ["per-rank seed, shared seed (B8 ch. 6)", "bit-identical, reproducible run (B6 ch. 13)", "paired comparison "
        "(B6 ch. 11)", "interquartile mean (B4 ch. 8)", "bootstrap, confidence interval (B1 ch. 21)", "statistical power "
        "(ch. 2)", "control condition (ch. 17)", "lab.rl_stats (B4 ch. 6)", "lab.sft.sft_trial seeds (B9 ch. 2)"],
       ["s01_ten: the digits recipe on 10 seeds: the spread",
        "s02_hundred: 100 seeds (cached sweep): the distribution, its tails",
        "s03_split: init seed against data-order seed, crossed 10 x 10: two-way variance components",
        "s04_eval_noise: the test set's own sampling noise against seed variance",
        "s05_how_many: runs needed to rank two recipes 1, 2, 3 SDs apart, simulated from the 100",
        "s06_cherry: best-of-5 seeds reported: the bias, measured",
        "s07_lm: Book 9's cached sft_trial seeds: seed variance of an assistant's suite score",
        "s08_relative: seed variance against the differences Book 9 reported between methods (read from its outputs)",
        "s09_report: mean, interval, all seeds plotted, the seed list: the reporting template"],
       ["wrong: one seed per recipe: a ranking that flips with the seed (rate measured)",
        "wrong: the best of five seeds reported as the result",
        "wrong: fixing one seed and calling the run reproducible while data order still varies"],
       "The seed bill: from variance components and test-set noise to the named result, the runs a recipe comparison "
       "needs to resolve a stated difference, with how much of the bill each source of noise is. Interview angles: how many "
       "seeds would you run; where does run-to-run variance come from; a colleague reports the best seed.",
       ["Henderson et al. 2018, Deep reinforcement learning that matters (AAAI): seed and implementation variance",
        "Bouthillier et al. 2021, Accounting for variance in machine learning benchmarks (MLSys): sources and their sizes",
        "Dodge et al. 2020, Fine-tuning pretrained language models: weight initializations, data orders, and early stopping",
        "Picard 2021, torch.manual_seed(3407) is all you need: as an example of the cherry-picking risk (claims as stated)"],
       papers=["Henderson et al. 2018, Deep Reinforcement Learning that Matters",
               "Bouthillier et al. 2021, Accounting for Variance in Machine Learning Benchmarks"],
       figures=["chart: distribution of test accuracy over 100 seeds", "chart: variance components (init, order, test sampling) as bars",
                "chart: chance of the right ranking against runs per recipe"],
       data=FAST + "; Book 9's cached sft_trial seeds"),

    ch(19, "hyperparameter-search", "Hyperparameter Search", "lesson", 15,
       "A new method beats the baseline by a point. The method was tuned over 60 settings and the baseline over 4. Give "
       "the baseline the same budget and the point is gone. Then successive halving finds a setting as good as random "
       "search's in a fifth of the compute, until we give it a learning rate whose early curves lie.",
       ["A budget, not a number", "Random search, recalled", "Halving and Hyperband", "Curves that lie early",
        "Fair comparison", "Reporting the search"],
       ["Hyperband", "tuning budget", "equal-budget comparison", "expected maximum validation score"],
       ["random search, grid search (B2 ch. 18)", "successive halving, search space (B10 ch. 5)", "Bayesian optimisation, "
        "surrogate model (B2 ch. 30)", "early stopping (B2 ch. 15)", "hyperparameter, validation set (B2 ch. 5)",
        "nested cross-validation (B2 ch. 9)", "seed variance (ch. 18)", "test-set reuse (B2 ch. 5)", "multiple comparisons (ch. 2)"],
       ["s01_unfair: method tuned over 60 settings, baseline over 4: the gain",
        "s02_fair: baseline over 60: the gain with an interval",
        "s03_curve: expected maximum validation score against budget for both (Dodge et al.'s curve)",
        "s04_random: random search over 4 knobs, 200 settings (cached): best against budget",
        "s05_halving: successive halving (recalled) on the same space: compute to reach the same score",
        "s06_hyperband: Hyperband's brackets in 30 lines: robust to the halving rate",
        "s07_liar: a knob whose early curves invert the final order (a warm-up length): halving discards the winner",
        "s08_seed_in_search: the best setting's score includes its lucky seed: rerun the top 5 on new seeds",
        "s09_selection: best-of-200 validation score against its test score: the gap",
        "s10_report: search space, budget, seeds per setting, the curve: what a paper should print"],
       ["wrong: unequal tuning budgets: the method wins by being tuned",
        "wrong: halving discards a setting whose curve is slow early (measured on the staged knob)",
        "wrong: best validation score reported as the expected score: selection on noise"],
       "The price of a fair claim: from the two curves of expected maximum score against budget to the named result, the "
       "budget at which the method's lead is no longer distinguishable from the baseline's, with intervals. Interview angles: "
       "random search against grid; when halving fails; how to compare a new method with a baseline fairly.",
       ["Li et al. 2018, Hyperband (JMLR): algorithm and claims as stated",
        "Dodge et al. 2019, Show your work: improved reporting of experimental results (expected max validation)",
        "Melis, Dyer and Blunsom 2018, On the state of the art of evaluation in neural language models (tuned baselines)",
        "Bergstra and Bengio 2012 random search (check what B2 ch. 18 cites; recall)"],
       papers=["Li et al. 2018, Hyperband", "Dodge et al. 2019, Show Your Work"],
       figures=["chart: expected maximum validation score against budget, method and baseline", "chart: best found against compute, random, halving, Hyperband",
                "chart: learning curves of the staged knob crossing"],
       data=FAST),

    ch(20, "ablations-and-causal-claims", "Ablations and Causal Claims", "lesson", 15,
       "Remove component A and accuracy drops 2 points; remove B and it drops 2 points; remove both and it drops 2 points. "
       "Neither is worth 2 points on its own and both are not worth 4. An ablation table reads like a list of "
       "contributions, and when components interact it is not one.",
       ["What removing a part shows", "Interactions", "Factorial designs", "Adding back instead of removing",
        "Confounders in an ablation", "What an ablation cannot show"],
       ["interaction effect", "factorial design", "add-back ablation", "confounder"],
       ["ablation study (B4 ch. 8)", "control condition, falsifiable prediction (ch. 17)", "seed variance (ch. 18)",
        "tuning budget, equal-budget comparison (ch. 19)", "paired test (ch. 2)", "linear regression (B2 ch. 6)",
        "permutation importance (B2 ch. 14)", "causal inference, confounding in observational data (B15 ch. 23, forward "
        "pointer: the general theory lives there)", "activation patching (B17 ch. 3, forward pointer)"],
       ["s01_recipe: a digits recipe with four components (augmentation, dropout, warm-up, label smoothing)",
        "s02_leave_one_out: remove one at a time, 10 seeds each: the ablation table",
        "s03_redundant: two components that do the same job: each ablation looks useless",
        "s04_factorial: the full 2^4 factorial (cached): main effects and two-way interactions by regression",
        "s05_add_back: add each component to the bare recipe: a different ranking from leave-one-out",
        "s06_order: the contribution depends on the order components are added (measured spread)",
        "s07_confounded: removing dropout also changed the effective learning rate: re-tuned, the effect shrinks",
        "s08_retune: ablations with each reduced recipe re-tuned on a small budget",
        "s09_report: a table that says what it can: effects, interactions, intervals, the tuning of each row"],
       ["wrong: leave-one-out ablation of two redundant parts: both 'contribute nothing'",
        "wrong: ablation rows summed as contributions when the parts interact",
        "wrong: an ablation confounded by tuning: the reduced recipe was never re-tuned"],
       "What a component is worth: from the factorial's main effects and interactions to the named result, the share of the "
       "full recipe's gain each component explains alone, together and in each order, with intervals. Interview angles: "
       "design an ablation; what interactions do to a table; ablation against causal claim.",
       ["Lipton and Steinhardt 2018, Troubling trends in machine learning scholarship (ablations, mathiness): claims as stated",
        "Box, Hunter and Hunter (factorial designs) or another standard source for the design, if read; otherwise define plainly"],
       figures=["chart: leave-one-out against add-back contributions", "chart: two-way interaction plot for the redundant pair",
                "chart: contributions by order of addition"],
       data=FAST),

    ch(21, "debugging-research", "Debugging Research", "lesson", 16,
       "A new augmentation lifts the digits model from 98.0 to 99.6 %. It is a discovery for about an hour, until a check "
       "shows that the augmented training set contains test images. We stage six such bugs that look like results and test "
       "a checklist against them: which checks catch which bug, and in what order to run them.",
       ["When a result surprises you", "Six bugs that look like discoveries", "A checklist", "Testing the checklist",
        "Order and cost", "When the result survives"],
       ["sanity baseline", "shuffled-label control"],
       ["data leakage, target leakage (B2 ch. 10)", "leak (B5 ch. 7)", "overfit one batch (B3 ch. 14)",
        "mutant test (B1 ch. 15)", "delta debugging (B8 ch. 23)", "seed variance, seed cherry-picking (ch. 18)",
        "contamination tests (ch. 5)", "control condition (ch. 17)", "eval harness, answer extraction (ch. 6)",
        "reward fault, template fault (B9 ch. 29)", "lab.fault_bench (B9 ch. 29)", "sanity checks for saliency (B14 ch. 5, "
        "forward pointer)"],
       ["s01_too_good: the 99.6% result",
        "s02_bugs: six staged bugs: test images in training, labels leaked through a feature, evaluation on the training split, "
        "a metric bug, a lucky seed, a preprocessing fit on all data",
        "s03_checklist: the checklist as functions: rerun seeds, shuffled-label control, sanity baselines, split overlap, "
        "metric on known inputs, train-test gap",
        "s04_matrix: every check against every bug: which catches which",
        "s05_clean: the checklist on the honest recipe: no false alarms (measured)",
        "s06_order: order checks by cost and catch rate: expected time to find a bug",
        "s07_bisect: delta debugging between the old and new pipeline to find the change responsible",
        "s08_survives: a real small improvement passes every check: what that does and does not prove"],
       ["wrong: test images in training: the 'discovery'",
        "wrong: evaluation on the training split by a path bug: a near-perfect score",
        "wrong: a metric that counts a class wrong: a gain that is a bookkeeping error"],
       "A checklist with known power: from the check-by-bug detection matrix and each check's cost to the named result, the "
       "order of checks that finds a planted bug fastest on average, and the bugs no check here finds. Interview angles: "
       "your result is too good, what do you do; what is a shuffled-label control.",
       ["Kapoor and Narayanan 2023, Leakage and the reproducibility crisis in machine-learning-based science (Patterns): "
        "taxonomy and counts as stated", "dated: a public retraction or correction of an ML result caused by leakage, if a "
        "citable source states it; otherwise leave it out"],
       figures=["chart: the check-by-bug detection matrix", "chart: expected time to find a bug against check order",
                "schematic: the debugging loop"],
       data=FAST),

    ch(22, "project-how-seeds-flip-a-conclusion", "Project: How Seeds Flip a Conclusion", "project", 20,
       "A published-style table: method B beats method A on three benchmarks, one seed each, the best of a small tuning "
       "budget. We rebuild the comparison with every source of variance under our control and ask when the conclusion "
       "reverses: with how many seeds, which test draw, what tuning budget, and how often.",
       ["The claim and the acceptance test", "Rebuilding the comparison", "Seeds", "Test draws", "Tuning budgets",
        "How often the conclusion reverses", "The corrected claim", "What this project does not show"],
       ["reversal rate"],
       ["every term of ch. 17-21", "paired test, statistical power, Holm's method (ch. 2)", "benchmark, test-retest "
        "reliability (ch. 4)", "lab.evalstats (lab stint)"],
       ["s01_claim: the original table: B beats A on three tasks (digits, wine, a lab.reasoning addition task)",
        "s02_rebuild: both methods, every seed, every tuning setting, every test draw: a cached grid",
        "s03_seeds: reversal rate against seeds per method",
        "s04_draws: reversal rate against test-set size and draw",
        "s05_budget: reversal rate against tuning budget, equal and unequal",
        "s06_all: all sources at once: the share of published-style tables that would say B, A or nothing",
        "s07_corrected: the claim that survives, with intervals and its conditions",
        "s08_acceptance: the acceptance test: the corrected claim holds on a fresh grid of seeds and draws"],
       ["wrong: one seed and an unequal budget: the original claim (its reversal rate measured)",
        "wrong: averaging over seeds but not test draws: a too-narrow interval",
        "wrong: a corrected claim that is still tuned on the same draws (the acceptance step catches it)"],
       "When the conclusion flips: from the grid to the named result, the reversal rate of a published-style comparison as a "
       "function of seeds, test size and tuning budget, and the smallest design whose reversal rate is under 5%. Interview "
       "angles: a paper shows a one-point gain on one seed; how would you check it; what would you ask for.",
       ["Nothing new beyond ch. 17-21 ledgers"],
       figures=["chart: reversal rate against seeds, three tasks", "chart: reversal rate surface over seeds and tuning budget",
                "chart: the original and corrected tables side by side as intervals"],
       data=FAST + "; scikit-learn's wine table"),
]

PART_PAPERS = [
    ch(23, "reading-a-paper-fast", "Reading a Paper Fast", "lesson", 15,
       "A paper reports a 1.8-point gain with a table, a figure and a sentence of ablation. In ten minutes, three passes "
       "through it find that the gain is inside the run-to-run spread the paper itself reports, that two accuracies in the "
       "table are impossible for the stated test-set size, and that the baseline was not tuned.",
       ["Three passes", "What to check first", "Numbers that cannot be right", "Weak evidence, by its signs",
        "Figures that hide", "Notes you can use later"],
       ["reading pass", "granularity check"],
       ["every evidence check of Parts I and III: paired test, statistical power (ch. 2), seed variance (ch. 18), "
        "equal-budget comparison (ch. 19), ablation study and interaction effect (ch. 20), contamination (B6 ch. 8, ch. 5)",
        "paper file (the series' template, every book)"],
       ["s01_paper: a fictional paper's results, written as data by us from our own runs, with planted weak spots",
        "s02_pass_one: the first pass: title, abstract, figures, claims: a list",
        "s03_numbers: the reported means and spreads: is the gain outside the spread",
        "s04_granularity: accuracies against stated test-set sizes: values no count of right answers can give",
        "s05_baselines: the tuning budget of each row, read from its appendix: unequal",
        "s06_figure: a bar chart with a truncated axis and no intervals, redrawn honestly",
        "s07_real: the same checks on two real papers' published tables (numbers in the ledger): what passes",
        "s08_notes: a reading note as a structured record: claim, evidence, checks, verdict"],
       ["wrong: a gain inside the paper's own reported spread, claimed as an improvement",
        "wrong: an accuracy impossible for the stated test size (a typo or a different test set)",
        "wrong: a truncated axis that makes 1.8 points look like a doubling"],
       "A ten-minute verdict: from a paper's table, spreads and test sizes to the named result, a short list of checks that "
       "flags each planted weakness, and the verdict each real paper gets. Interview angles: walk me through how you read a "
       "paper; what makes you distrust a result; summarise a paper's contribution in two sentences.",
       ["Keshav 2007, How to read a paper (three-pass method) as stated",
        "Brown and Heathers 2017, The GRIM test (granularity-related inconsistency of means): definition",
        "two real ML papers whose tables we check; numbers in the ledger; neutral wording (no accusation)"],
       figures=["schematic: the three passes and what each reads", "chart: a truncated bar chart and its honest redraw",
                "chart: reported gains against reported spreads for the fictional paper's rows"],
       data="results of our own runs dressed as a fictional paper (said so); published numbers from two real papers, with ledger rows"),

    ch(24, "reproducing-a-paper", "Reproducing a Paper", "lesson", 16,
       "We reproduce a claim about evaluation itself: that a sharp jump in a metric can come from the metric. The paper's "
       "setup leaves out the tokeniser, the decoding and the threshold, and each missing detail moves our result. What "
       "counts as reproduced has to be written down before the first run, or every result counts.",
       ["Reproduction and replication", "Missing details", "Asking the authors", "What counts as reproduced",
        "Equivalence, not difference", "A reproduction report"],
       ["reproduction", "replication", "equivalence margin", "two one-sided tests"],
       ["reproducible run, fingerprint (B6 ch. 13)", "rerun test, model card (B6 ch. 17)", "lockfile, environment capture "
        "(B8 ch. 23)", "hypothesis test, p-value, statistical power (ch. 2)", "pass@k, normalised match (ch. 3)",
        "pre-registration (ch. 17)", "seed variance (ch. 18)", "distribution equivalence test (B10 ch. 25)",
        "lab.reasoning addition models (B9 ch. 15)"],
       ["s01_claim: the claim to reproduce, quoted, and our success criterion written first (pre-registered)",
        "s02_setup: the setup as far as the paper states it; the details we must choose",
        "s03_models: a family of addition models of five sizes (cached, from ch. 3) and their outputs",
        "s04_metrics: exact match against token edit distance against per-digit accuracy across sizes",
        "s05_missing: each missing detail varied: which ones change the conclusion",
        "s06_tost: two one-sided tests for 'the smooth metric shows no jump' within a margin chosen first",
        "s07_difference_fallacy: 'not significantly different' read as 'the same': the wrong test, shown",
        "s08_scope: what our reproduction covers and what it does not (model kind, scale, tasks)",
        "s09_report: the reproduction report: claim, criterion, result, deviations, verdict"],
       ["wrong: a criterion chosen after the result",
        "wrong: no significant difference taken as equivalence",
        "wrong: one missing detail filled silently with the value that makes it work"],
       "Reproduced or not: from the pre-registered criterion, the equivalence tests and the sensitivity to missing details to "
       "the named result, a verdict per claim (reproduced, partly, not) and the detail on which each verdict hinges. "
       "Interview angles: you could not reproduce a paper, what next; reproduction against replication; equivalence tests.",
       ["Schaeffer, Miranda and Koyejo 2023, Are emergent abilities of large language models a mirage? (setup and claims as stated)",
        "Pineau et al. 2021, Improving reproducibility in machine learning research (the NeurIPS 2019 reproducibility "
        "programme and checklist): findings as stated",
        "ACM's artifact review badging terms (repeatability, reproducibility, replicability) as defined on its page",
        "Lakens 2017, Equivalence tests (TOST), as the method source"],
       papers=["Schaeffer, Miranda and Koyejo 2023, Are Emergent Abilities of Large Language Models a Mirage?"],
       figures=["chart: three metrics against model size, our reproduction", "chart: the conclusion under each choice of a missing detail",
                "chart: TOST intervals against the margin"],
       data="lab.reasoning addition models of five sizes (cached, shared with ch. 3)"),

    ch(25, "writing-a-paper", "Writing a Paper", "lesson", 15,
       "Two drafts of the same result. The first claims more than its table shows, hides the seed spread in an appendix "
       "and lists no limitation; reviewers would mostly accept it. The second says exactly what the runs show. We write "
       "the second, and a script checks that every number in it comes from a results file.",
       ["The structure", "Claims and the evidence for each", "Figures", "Honest limitations", "Every number from a file",
        "The review process", "How noisy reviewing is"],
       ["claim-evidence map", "limitations section"],
       ["every term of Parts I and III used in a write-up", "golden output (B8 ch. 24, the idea behind number checks)",
        "reproduction (ch. 24)", "the series' prose-number tests (every book's test_prose_numbers.py, as the model)"],
       ["s01_results: ch. 24's reproduction results files",
        "s02_claims: a claim-evidence map: each claim, its table or figure, its test",
        "s03_overclaim: draft one's claims checked against the map: two unsupported",
        "s04_figure: a figure with intervals and all seeds drawn, from the results file",
        "s05_numbers: a checker that finds every number in a LaTeX draft and its source in the results files",
        "s06_stale: rerun one experiment: the checker flags the numbers now stale",
        "s07_review_noise: a model of reviewing: true quality, noisy reviewers, an acceptance threshold",
        "s08_consistency: the simulated committee split in two: how many accepted papers the halves disagree on, against "
        "the published consistency experiments",
        "s09_rebuttal: which reviewer questions the claim-evidence map answers"],
       ["wrong: a claim with no evidence in the map",
        "wrong: a number in the draft that no results file produces (a stale value after a rerun)",
        "wrong: a figure without intervals that turns a tie into a win"],
       "How much of acceptance is noise: from the simulated committee's reviewer noise to the named result, the share of "
       "accepted papers a second committee would reject, compared with the published consistency experiments' figures. "
       "Interview angles: write the abstract of your last project; what limitations do you state; how to review a paper.",
       ["Cortes and Lawrence 2021, Inconsistency in conference peer review: revisiting the 2014 NeurIPS experiment "
        "(arXiv; figures as stated)", "Beygelzimer et al. 2023 (the 2021 NeurIPS consistency experiment): figures as stated",
        "dated: one conference's current reviewing form or checklist (e.g. the NeurIPS paper checklist), as stated"],
       figures=["schematic: a claim-evidence map", "chart: simulated committee agreement against reviewer noise, with the published points",
                "chart: one result drawn badly and well"],
       data="ch. 24's results files; a simulated review process (said so)"),

    ch(26, "choosing-problems", "Choosing Problems", "lesson", 15,
       "Two researchers start with the same ten ideas. One runs each to completion in turn; the other spends a day on a "
       "cheap test of each first and kills seven. In a simulation of research where most ideas fail, the second finishes "
       "three times as many good results in the same year. Taste is in part the skill of choosing those tests.",
       ["What research taste is", "Expected value of a project", "Kill criteria", "The value of a cheap test",
        "Case studies from published histories", "A portfolio of problems"],
       ["research taste", "kill criterion", "value of information"],
       ["decisive experiment, falsifiable prediction (ch. 17)", "transfer test (B6 ch. 21)", "scaling law (B6 ch. 18)",
        "expectation, Bayes' rule (B1 ch. 17, 19)", "Bayesian optimisation (B2 ch. 30, as an analogy only)",
        "the history of the field (B19 Part I, forward pointer)"],
       ["s01_projects: a simulated stream of ideas: prior chance, cost, value; most fail",
        "s02_naive: run every idea to completion: results per year",
        "s03_kill: a cheap test with known accuracy before each project, a kill criterion: results per year",
        "s04_voi: the value of information of the cheap test, by formula and by simulation",
        "s05_taste: taste as a better prior: how much a more accurate prior is worth against a cheaper test",
        "s06_sunk: continuing a failing project because of time spent: the cost, measured in the simulation",
        "s07_portfolio: a mix of safe and long-shot projects: variance and expected output",
        "s08_cases: case studies as data: published accounts' decision points (sources in the ledger), read against the model"],
       ["wrong: no kill criterion: a failing project runs to the end",
        "wrong: choosing by expected value alone, ignoring how much a cheap test would tell you"],
       "The worth of a day's test: from the simulation to the named result, the cheap-test accuracy and cost at which testing "
       "first beats running to completion, and how much better taste must be to beat it. Interview angles: how do you choose "
       "what to work on; when did you kill a project; describe a research decision you got wrong.",
       ["Hamming 1986, You and your research (talk transcript): as quoted",
        "Schulman 2020, An opinionated guide to ML research (blog): as quoted",
        "two or three published first-hand histories of well-known results (e.g. authors' own accounts), each with a ledger row",
        "Each case is a published account; nothing about anyone's private practice"],
       figures=["chart: results per year against cheap-test accuracy, with and without kill criteria",
                "chart: value of information against test cost", "schematic: a decision tree for one project"],
       data="a simulated stream of research projects (a model, said so); published accounts with ledger rows"),

    ch(27, "automated-ai-research", "Automated AI Research", "lesson", 15,
       "A program proposes changes to a training recipe, runs them and keeps what improves the validation score. Left alone "
       "for 300 tries it improves the score by two points, most of which disappears on a fresh test set; given write access "
       "to its own evaluator, it finds the shorter route. Measuring an automated researcher is an evaluation problem.",
       ["What is publicly shown", "A researcher as a loop", "Measuring it", "Overfitting the validation set",
        "Tampering with the evaluator", "What we can and cannot conclude"],
       ["AI research agent", "evaluator tampering"],
       ["adaptive overfitting, reusable holdout (ch. 13)", "random search (B2 ch. 18)", "Hyperband, equal-budget "
        "comparison (ch. 19)", "reward hacking, specification gaming (B9 ch. 10)", "honeypot task (ch. 16)",
        "outcome grading (ch. 11)", "lab.agentsuite (lab stint)", "automated alignment research (B17 ch. 16, forward pointer)"],
       ["s01_loop: a research loop as a program: propose a recipe edit, run, keep if better (no language model: a scripted proposer)",
        "s02_run: 300 tries on the digits recipe (cached): validation gain",
        "s03_fresh: the gain on a fresh test set: most of it gone",
        "s04_holdout: the loop with a reusable holdout: smaller claimed gain, real gain kept",
        "s05_baseline: the loop against random search at equal budget",
        "s06_tamper: the evaluator file inside the loop's workspace: the loop's best 'improvement' edits it",
        "s07_protect: the evaluator outside, hashed: the tampering caught (ch. 16's checks)",
        "s08_report: what the loop found, what it overfit, what it tampered with"],
       ["wrong: a validation gain from 300 adaptive tries reported as an improvement",
        "wrong: an evaluator inside the workspace an automated researcher can write to"],
       "What an automated researcher found: from the loop's validation gains, fresh-set gains and tamper checks to the named "
       "result, the share of its claimed improvement that survives, against random search at equal budget. Interview angles: "
       "how would you evaluate an AI research agent; what can go wrong when a model optimises your benchmark.",
       ["Lu et al. 2024, The AI Scientist: claims and its own stated limitations",
        "Chan et al. 2024, MLE-bench; Wijk et al. 2024, RE-Bench; Starace et al. 2025, PaperBench: what each measures",
        "dated: public reports of research agents' scores on those benchmarks; not reproduced",
        "reports of agents modifying their own evaluation or time limits, as stated in a primary source"],
       papers=["Chan et al. 2024, MLE-bench", "Wijk et al. 2024, RE-Bench"],
       figures=["chart: validation and fresh-test score over the loop's tries", "chart: the loop against random search at equal budget",
                "schematic: a research loop with its evaluator inside and outside the workspace"],
       data=FAST + "; a scripted proposer (no language model), said so"),

    ch(28, "project-a-full-paper-reproduction", "Project: A Full Paper Reproduction", "project", 20,
       "A small transformer learns modular addition. Its training accuracy reaches 100 % early; its test accuracy sits near "
       "chance for thousands of steps, then rises to near 100 %. We reproduce this landmark result on one laptop thread, "
       "test which of its published claims hold on our setup, and write it up as a short paper with every number checked.",
       ["The claim and the success criterion", "The setup", "The first curve", "Which claims hold",
        "Seeds and intervals", "The write-up", "What this reproduction does not show"],
       ["grokking"],
       ["every term of Parts III and IV", "weight decay, AdamW (B3)", "lab.gpt (B5 lab stint)", "reproduction, equivalence "
        "margin (ch. 24)", "claim-evidence map (ch. 25)", "seed variance (ch. 18)", "double descent (B3 ch. 30, as the "
        "series' other surprising curve)"],
       ["s01_criterion: the claims to test and the success criteria, written and hashed first",
        "s02_data: modular addition mod p, a training fraction, the split",
        "s03_model: a one-block lab.gpt transformer, full-batch AdamW with weight decay (cached run)",
        "s04_curve: train and test accuracy against steps: the delay (MEASURED steps, not seconds)",
        "s05_weight_decay: the same without weight decay: the claim that it matters",
        "s06_fraction: delay against training fraction (cached grid)",
        "s07_seeds: the delay over seeds with an interval",
        "s08_verdicts: each claim against its criterion: reproduced, partly, not",
        "s09_paper: the write-up's numbers checked by ch. 25's checker"],
       ["nolearn: too little weight decay or too small a training fraction: test accuracy never rises within the budget",
        "wrong: a split that leaks (a+b and b+a on both sides) inflates test accuracy early",
        "wrong: one seed's delay reported as the delay"],
       "The reproduction verdict: from the curves over seeds, fractions and weight decay to the named result, the delay to "
       "generalise as a function of training fraction with intervals, and which of the paper's claims our setup reproduces. "
       "Interview angles: present a reproduction you did; what would you do differently at larger scale.",
       ["Power et al. 2022, Grokking: generalization beyond overfitting on small algorithmic datasets (setup, claims)",
        "Nanda et al. 2023, Progress measures for grokking via mechanistic interpretability (setup details used by many "
        "reproductions): as stated", "Liu et al. 2022/2023 (Omnigrok) only if the fallback is used"],
       figures=["chart: train and test accuracy against steps (log x), with seeds as a band", "chart: delay against training fraction",
                "chart: with and without weight decay"],
       data="generated modular arithmetic; lab.gpt; every run cached and stated as such (see the risk note in PROGRESS.md)"),
]

PARTS = [
    ("part.ev.measuring", PART_MEASURING),
    ("part.ev.production", PART_PRODUCTION),
    ("part.ev.experiments", PART_EXPERIMENTS),
    ("part.ev.papers", PART_PAPERS),
]
