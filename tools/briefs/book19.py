"""Phase A briefs of One Artificial Intelligence Book 19, The Industry. Read by tools/make_briefs.py.

Everything here is a plan: what a step prints decides what the chapter says, and every external fact is a lead until a
ledger row (URL, access date, evidence) says otherwise. Nothing below was taken from a model's memory into print.

The book is a reference book: history, the field, the rules, careers. It has the fewest tutorials of the series and
two projects (ch. 11 and 24). Its code is analysis code over small derived tables typed by hand from public pages,
filings and papers (data/industry/*.csv, one ledger id per row), plus a few small reproductions on stand-ins (a
perceptron on XOR, a rule-based expert system, an exact-match metric on generated scores, an audit of this repository's
own code). The listing count of each chapter is given in its "kind" line: it is the honest count for what the chapter
has to compute, not the series' 10 (check_chapter.py's floor; see sources/industry/PROGRESS.md).

Rules special to this book (run file sources/BATCH_BOOKS_11_16-19.md):
  - no individual's pay, anywhere; pay appears only as structure, as firm-posted ranges for a role, or as official
    statistics of an occupation; no executive's or named employee's pay, even from a proxy statement;
  - a practice, number or event is attributed to a named organisation only with a citable public source for exactly
    that attribution, and every lab is held to the same standard (same kind of source, same kind of claim, same tone);
  - law, regulation, cases, prices, postings, headcounts, valuations and revenues go in `dated` boxes, stated neutrally
    as what the text or the ruling says, with the date; no legal advice; a case's status is "as of" a date;
  - criticism only from court or regulator records, stated with the outcome;
  - no dataset download: tables are typed by hand from pages read (each row a ledger id); a bulk file (a whole job
    board's JSON, an Epoch AI or AI Index CSV, BLS bulk files) needs the user's approval first ("Data to approve");
  - nothing about the user personally; no interview question attributed to a firm; all questions are new.

Notation: Book 5's for models (P parameters is Book 6's; d, h, N, T); C training compute in FLOP; D tokens; money in US
dollars of the year stated, deflated only where a chapter says so (and then with the deflator's ledger row).
"""

SLUG = "industry"
PFX = "ind"
HEAD = "One Artificial Intelligence Book 19 --- The Industry"


def ch(num, slug, title, kind, pages, listings, hook, sections, defines, uses, arc, failures, problem, facts,
       papers=(), figures=(), lab=(), data="derived tables in data/industry/ (typed from ledgered pages); no download"):
    return dict(slug=f"{num:02d}-{slug}", title=title, kind=f"{kind}, {pages} pp, about {listings} listings",
                hook=hook, sections=list(sections), defines=list(defines), uses=list(uses), arc=list(arc),
                failures=list(failures), problem=problem, facts=list(facts), papers=list(papers),
                figures=list(figures), lab=list(lab), data=data)


# ---------------------------------------------------------------------------------------------------------------------
# Part I: History. Books 2 and 3 do not open with history (checked 2026-11-13), so the history of the field as a whole
# is owned here; techniques are recalled from their owner chapters and never re-taught.
# ---------------------------------------------------------------------------------------------------------------------
PART_HISTORY = [
    ch(1, "from-dartmouth-to-expert-systems", "From Dartmouth to Expert Systems", "lesson", 15, 8,
       "A perceptron of 1958 learns AND in a handful of passes over four examples. Given XOR it runs for ten thousand "
       "passes and never gets all four right, and nothing in its output says it never will. That small fact, proved "
       "in general in 1969, is one thread of the field's first funding winter; the other is a promise made in 1955 "
       "about what a summer's work would do.",
       ["The proposal of 1955", "Learning machines and their limit", "Symbols, search and the first winter",
        "Expert systems", "The second winter", "What the early decades left"],
       ["AI winter", "perceptron", "perceptron learning rule", "expert system", "knowledge engineering",
        "forward chaining"],
       ["heuristic, A* search, STRIPS, classical planning (B2 ch. 1, 3)", "multilayer perceptron (B3 ch. 7)",
        "backpropagation as reverse mode (B1 ch. 12)", "overfitting (B2 ch. 5)"],
       ["s01_timeline: load data/industry/timeline.csv (event, year, kind, ledger id); events per decade by kind; "
        "assert every row cites a ledger id",
        "s02_perceptron: the perceptron learning rule on AND, 4 examples; epochs to convergence",
        "s03_xor: the same rule on XOR with an epoch cap: never converges, best accuracy 3 of 4 (failure nolearn)",
        "s04_xor_hidden: one hidden layer trained by gradient descent (recall B3 ch. 7) solves XOR; a pointer, not a lesson",
        "s05_rules: a 20-rule forward-chaining expert system for a toy domain (invented: diagnosing a bicycle), "
        "facts and rules as data; answers on its test cases",
        "s06_brittle: a case outside its rules: a confident wrong answer, no notion of 'I do not know' (failure wrong)",
        "s07_maintenance: rules added to fix cases, and the interactions they create (pairs of rules that fire "
        "together); counted, not dramatised",
        "s08_winters: the timeline's funding events (reports, programme ends) beside the decade counts: chart data"],
       ["nolearn: the perceptron on XOR loops forever without an epoch cap; with the cap it stops at 3 of 4, a "
        "number that looks like progress",
        "wrong: the expert system answers a case none of its rules was written for, confidently and wrongly"],
       "The proposal and the bill: from the 1955 proposal's stated budget and duration (ledgered) and the published "
       "accounts of what followed, compute what was promised per researcher-month, then follow two later programmes "
       "(their stated budgets and durations, ledgered) through to their stated outcomes. Named result: the promise "
       "ratio, stated outcomes over stated goals, as a table, with what it cannot measure. Interview angles: why did "
       "the perceptron stall; what made expert systems expensive to keep. Roles research, applied.",
       ["Dartmouth proposal (McCarthy, Minsky, Rochester, Shannon, 31 Aug 1955): text, dates, requested budget",
        "Rosenblatt 1958 Psychological Review perceptron paper; Mark I perceptron (Cornell Aeronautical Laboratory)",
        "Minsky and Papert, Perceptrons (1969): the claim about XOR/parity as stated (secondary accounts if unread)",
        "ALPAC report (1966, National Academy of Sciences) on machine translation: its conclusion",
        "Lighthill report (1973, Science Research Council): its categories and conclusion",
        "Mansfield Amendment (1969) and DARPA's shift to mission-directed research: from a reputable history "
        "(NRC Funding a Revolution 1999, ch. 9; Nilsson, The Quest for AI, 2009)",
        "Japan's Fifth Generation Computer Systems project (1982-1992): dates, stated goals, outcome",
        "DARPA Strategic Computing Initiative (1983-1993): dates and stated budget",
        "MYCIN (Shortliffe 1976) and XCON/R1 at DEC (McDermott 1982): rule counts and reported use",
        "Lisp machine market collapse 1987: from a reputable history, dated",
        "Weizenbaum 1966 ELIZA (CACM): what it did, if mentioned"],
       figures=["schematic: timeline 1943-1993 with the two winters shaded (TikZ, from timeline.csv)",
                "chart: perceptron errors per epoch, AND against XOR",
                "schematic: forward chaining over the toy rule base, facts to conclusion"]),

    ch(2, "the-statistical-turn-and-the-neural-revival", "The Statistical Turn and the Neural Revival", "lesson", 15,
       7,
       "In 2010 the best entry in the ImageNet challenge got about 28 images in 100 wrong on its top-5 measure. In "
       "2012 a network trained on two consumer graphics cards got about 15 wrong, and the runner-up about 26. The "
       "algorithm was mostly from the 1980s and 1990s; what was new was the data, the hardware and a shared test that "
       "made the gap impossible to argue with.",
       ["Statistics wins on shared tasks", "The common task framework", "Data, GPUs and ImageNet",
        "The revival in numbers", "Deep learning spreads: speech, translation, games"],
       ["common task framework", "top-k error"],
       ["convolutional network (B3 ch. 16)", "LSTM (B3 ch. 18)", "dropout (B3 ch. 13)", "learning rate, SGD (B1 ch. 25)",
        "GPU (Book 7 ch. 3, reserved: one sentence and a pointer)", "self-play, AlphaZero (B4 ch. 17)",
        "hypothesis testing on a benchmark (B11 ch. 2, this run)", "benchmark design (B11 ch. 4, this run)"],
       ["s01_rules_vs_data: a hand-written rule classifier against logistic regression on scikit-learn's digits "
        "(bundled), as the training set grows: the statistical turn in one table (mechanism on a stand-in)",
        "s02_curve: accuracy against training-set size for both, chart data",
        "s03_ilsvrc: load ilsvrc.csv (year, winner, top-5 error, top-1 where stated, ledger); the yearly winning error",
        "s04_mixed: a series that mixes top-1 and top-5 makes 2014 look worse than 2013 (failure wrong)",
        "s05_fixed: one metric per series, the error halving time fitted on the clean series",
        "s06_topk: top-1 and top-5 error computed on our own digits classifier, so the definitions are measured",
        "s07_spread: the shared-task results of speech, translation and games in one dated table"],
       ["wrong: a winners' series that mixes top-1 and top-5 errors shows a regression that never happened"],
       "The benchmark that ended an argument: from the ILSVRC table compute each year's gap between winner and "
       "runner-up, its share of the previous error, the error halving time, and the number of test images behind a "
       "one-point difference (with B11's paired test recalled). Named result: the 2012 gap in standard errors. "
       "Interview angles: why did deep learning win in 2012 and not 1998; what does a shared test buy and cost. Roles "
       "research, applied.",
       ["Donoho, 50 Years of Data Science (2017): the common task framework, attributed to Liberman",
        "DARPA/NIST speech and TREC evaluation campaigns: start dates (NIST pages)",
        "Jelinek's IBM speech group and statistical MT (Brown et al. 1990/1993 CL papers): dates",
        "ILSVRC results 2010-2017 from the official results pages and Russakovsky et al. 2015 (IJCV)",
        "Krizhevsky, Sutskever, Hinton 2012 (NeurIPS): two GTX 580 GPUs, five to six days, top-5 error 15.3%",
        "Deng et al. 2009 ImageNet (CVPR): images and categories at release",
        "Raina, Madhavan, Ng 2009 GPU training; Ciresan et al. 2011/2012 GPU CNNs: dates and claims",
        "Hinton et al. 2012 speech (IEEE Signal Processing Magazine); Sutskever et al. 2014 seq2seq; Wu et al. 2016 GNMT",
        "Silver et al. 2016 AlphaGo (Nature): match date and result",
        "Rumelhart, Hinton, Williams 1986 (Nature) and LeCun et al. 1989/1998: dates only"],
       papers=["Krizhevsky, Sutskever and Hinton, 2012, ImageNet Classification with Deep Convolutional Neural Networks"],
       figures=["chart: ILSVRC winning top-5 error by year, with the 2012 gap marked",
                "chart: accuracy against training-set size, rules against statistics (digits)",
                "schematic: the common task framework as a loop (data, task, metric, leaderboard)"],
       data="scikit-learn's bundled digits; derived tables in data/industry/ (typed from ledgered pages)"),

    ch(3, "the-transformer-era", "The Transformer Era", "lesson", 15, 7,
       "A model is asked to add two three-digit numbers. Measured by exact match, it is useless at one size and good "
       "at the next, as if a skill switched on. Measured digit by digit, the same models improve smoothly. Both curves "
       "come from the same numbers; which one a paper plots decides whether it reports an emergent ability.",
       ["From word vectors to attention", "One architecture for everything", "Scale and in-context learning",
        "Instruction following and the chat interface", "Reasoning models", "Emergence: the debate"],
       ["foundation model", "in-context learning", "emergent ability"],
       ["word vectors (B5 ch. 5 recall; Mikolov et al. paper file in Book 5)", "attention, transformer (B3 ch. 19-20)",
        "GPT, transformer block (B5 ch. 8)", "BERT (paper file in Book 3)", "few-shot prompt (B9 ch. 1)",
        "RLHF, InstructGPT (B9 ch. 6, paper file in Book 9)", "chain of thought, reasoning (B9 ch. 15-16)",
        "scaling law (B6 ch. 18)", "contamination (B6 ch. 8)"],
       ["s01_releases: load releases.csv (model, organisation, date, kind of release, ledger): the era as a table",
        "s02_gaps: months between architecture paper and first large model built on it",
        "s03_digits: generated per-digit accuracies that rise smoothly with a model-size index (seeded, said in print)",
        "s04_exact: the same scores under exact match over k digits: a jump (failure wrong, the metric made it)",
        "s05_metric: Schaeffer et al.'s argument checked: exact match = p^k under independence, and where it fails",
        "s06_arxiv: counts of arXiv papers by year with 'transformer' in the title (typed from arXiv API counts, "
        "ledgered; not a download)",
        "s07_icl: what in-context learning means on our own BASE model: a few-shot prompt barely moves it (honest, "
        "measured here; the capability is not reproduced)"],
       ["wrong: an exact-match metric turns a smooth per-digit improvement into an apparent sudden ability"],
       "The emergence audit: given a table of per-token accuracies at five model sizes for tasks of 1 to 8 tokens, "
       "compute exact-match curves, find where each 'emerges' by a threshold, show the threshold moves with k, and "
       "decide which claims survive a continuous metric. Named result: the emergence threshold as a function of k. "
       "Interview angles: what changed in 2017, 2020 and 2022; is emergence real. Roles research, pretraining.",
       ["Brown et al. 2020 GPT-3 (arXiv 2005.14165): 175B parameters, 300B tokens, few-shot results, in-context learning",
        "Bommasani et al. 2021 'On the Opportunities and Risks of Foundation Models' (arXiv 2108.07258): the term",
        "Wei et al. 2022 'Emergent Abilities of Large Language Models' (TMLR, arXiv 2206.07682): definition",
        "Schaeffer, Miranda, Koyejo 2023 'Are Emergent Abilities of LLMs a Mirage?' (NeurIPS, arXiv 2304.15004)",
        "Radford et al. 2018/2019 GPT and GPT-2 release dates and staged release of GPT-2",
        "ChatGPT launch date (OpenAI announcement, 30 Nov 2022)",
        "First reasoning-model announcements (2024) from each lab's own page, equal treatment",
        "Peters et al. 2018 ELMo; Howard and Ruder 2018 ULMFiT: dates",
        "arXiv API counts for 'transformer' in titles by year (query recorded, date)"],
       papers=["Brown et al., 2020, Language Models are Few-Shot Learners"],
       figures=["chart: exact match against per-digit accuracy over model size, k = 1, 3, 8",
                "schematic: timeline 2013-2025 of architectures and releases",
                "chart: arXiv titles with 'transformer' by year"],
       data="generated per-digit scores (seeded); the base model (lab.base_model, cached); derived tables in data/industry/"),

    ch(4, "the-scaling-record", "The Scaling Record", "lesson", 15, 8,
       "Two published numbers describe the same model: 671 billion parameters, and 37 billion used for each token. "
       "Put the first into the usual six-times-parameters-times-tokens rule and the model seems to have used about "
       "eighteen times the compute its own report gives. A record of scale is only as good as the rule used to "
       "fill each row.",
       ["What is counted, and how", "Compute over time", "Data over time", "Cost over time",
        "Hardware price-performance", "What the record leaves out"],
       ["training compute estimate", "doubling time", "hardware price-performance"],
       ["FLOP, parameter count, the 6PD rule (B5 ch. 12, B6 ch. 19)", "compute budget, tokens per parameter (B6 ch. 19)",
        "mixture of experts, active parameters (B5 ch. 18)", "published run sizes (B6 ch. 24 dated box: recalled, "
        "not repeated)", "bootstrap (B1 ch. 21)", "least squares (B1)", "accelerator, GPU (Book 7 ch. 3-4, reserved)"],
       ["s01_table: load models.csv (model, organisation, date, parameters, active parameters, tokens, stated compute, "
        "stated GPU-hours, ledger ids): about 25 models whose papers state their numbers",
        "s02_estimate: 6PD from the stated numbers against stated compute, row by row",
        "s03_moe: the rule with total parameters on a mixture of experts (failure wrong); with active parameters",
        "s04_trend: log-linear fit of compute against date, doubling time with a bootstrap interval",
        "s05_selection: the same fit on the subset a press list would pick: the doubling time moves (honest range)",
        "s06_tokens: tokens and tokens per parameter over time against the compute-optimal ratio (B6 recalled)",
        "s07_hardware: price-performance of accelerators from datasheets and launch prices (FLOP/s per dollar), "
        "with its doubling time",
        "s08_cost: final-run cost where a paper states GPU-hours and a price: two rows only, said as such"],
       ["wrong: 6PD with total parameters overstates a mixture of experts' compute by the ratio of total to active",
        "wrong (in prose or exercise): a trend fitted on a selected list moves the doubling time"],
       "The 10^26 question: from the table's fitted trend and its interval, estimate when the largest public estimate "
       "crosses 10^26 FLOP, what that run costs at the price-performance trend, and how far the answer moves with the "
       "selection and the rule. Named result: the crossing date with its interval. Interview angles: estimate a "
       "model's training compute; why can't public data settle the frontier's size. Roles pretraining, research.",
       ["Each model row from its own paper or model card: GPT-3, Gopher, Chinchilla, PaLM, OPT-175B, BLOOM, LLaMA 1-3, "
        "Llama 3.1 405B (3.8e25, 30.84M H100 GPU-hours), Falcon 180B, DeepSeek-V3 (671B/37B active, 14.8T tokens, "
        "2.788M H800 GPU-hours), Qwen, OLMo 2, Mixtral, gpt-oss (equal treatment: only what each report states)",
        "Epoch AI's published methods for compute estimation and its trend estimates (read pages, cite; no CSV)",
        "Sevilla et al. 2022 'Compute Trends Across Three Eras of Machine Learning' (arXiv 2202.05924)",
        "Stanford AI Index report figures on training cost (latest edition), cited as their estimates",
        "Accelerator datasheet peak FLOP/s and launch prices from vendor pages or filings (dated)"],
       figures=["chart: training compute estimate against date, log axis, with the fitted trend and band",
                "chart: tokens per parameter against date",
                "chart: hardware price-performance against date, log axis"]),
]

# ---------------------------------------------------------------------------------------------------------------------
# Part II: The field. Closes with the first of the book's two projects.
# ---------------------------------------------------------------------------------------------------------------------
PART_FIELD = [
    ch(5, "kinds-of-lab", "Kinds of Lab", "lesson", 15, 6,
       "Count the notable models of one year by organisation, and a lab that merged with another halfway through "
       "appears twice, once under each old name, and neither looks as large as it is. Classifying the organisations "
       "that build models is harder than it sounds, because they change shape: names merge, nonprofits gain "
       "for-profit subsidiaries, and startups become divisions.",
       ["Five kinds of organisation", "How they are funded and governed", "What each publishes",
        "Academia's share", "Moving between kinds"],
       ["frontier lab", "public benefit corporation"],
       ["model release (B5 ch. 19)", "training compute estimate (ch. 4)", "open-weight model (ch. 6, forward)"],
       ["s01_orgs: load orgs.csv (organisation, kind, founded, structure as of a date, parent, ledger)",
        "s02_join: count ch. 4's models by organisation with a plain name join (failure wrong: merged labs split)",
        "s03_aliases: an alias table with dates (renames and mergers, ledgered); the corrected counts",
        "s04_kinds: models and largest compute by kind of organisation and year",
        "s05_academia: industry against academia share of notable models, from the AI Index's published counts "
        "(read, cited), beside our own small table; why they differ",
        "s06_publish: what each kind publishes (paper, weights, card) from releases.csv"],
       ["wrong: a name join counts a merged lab as two smaller ones"],
       "Classify the field: given a dated list of organisations with structure events (founding, investment, "
       "merger, conversion), build the alias table, assign kinds at each date, and recount a year's models. Named "
       "result: the share of the year's largest-compute models by kind, with and without the alias table. Interview "
       "angles: how does a lab's structure shape what it publishes. Roles research, applied.",
       ["Each organisation's structure from its own pages or filings, equal treatment: OpenAI (nonprofit and PBC "
        "recapitalisation, 2025), Anthropic (PBC, Long-Term Benefit Trust), Google DeepMind (merger April 2023), "
        "Meta (FAIR, superintelligence lab 2025), xAI, Mistral, Cohere, DeepSeek, Alibaba Qwen, Ai2, EleutherAI, "
        "Hugging Face, Microsoft AI",
        "Delaware General Corporation Law sec. 362 (public benefit corporation): text",
        "Stanford AI Index (latest): industry vs academia notable models counts; Epoch AI notable-models criteria",
        "Funding rounds only as stated by the company or filings (dated box), no valuation from rumour"],
       figures=["chart: notable models by kind of organisation and year",
                "schematic: the alias graph of merged and renamed labs (dated)"]),

    ch(6, "open-and-closed-models", "Open and Closed Models", "lesson", 15, 7,
       "A licence checker reads the licence name of each released model and approves any whose family it knows to be "
       "permissive. It approves a use that one licence forbids above a number of monthly users, and another forbids "
       "for a purpose listed in an attached policy. Openness is a set of terms, and a release can be open in some and "
       "closed in others.",
       ["What can be released", "Licences, clause by clause", "Acceptable-use policies", "The case for openness",
        "The case for restraint", "The capability gap over time"],
       ["open-weight model", "open-source AI", "staged release"],
       ["model release, model config (B5 ch. 19)", "model card (B6 ch. 17)", "licence metadata, SPDX (B6 ch. 2)",
        "distillation (B9 ch. 27)", "fine-tuning, LoRA (B3 ch. 21, B9 ch. 3)", "acceptable-use policy (B18 ch. 6, this run: recalled)",
        "threat modelling, misuse (B18 ch. 1, this run: prose pointer)"],
       ["s01_licences: load licences.csv (release, licence, commercial use, user threshold, use restrictions, "
        "attribution, derivative terms, ledger): one row per release, each clause typed from the licence text",
        "s02_naive: a checker keyed on the licence family (failure wrong: approves a forbidden use)",
        "s03_clauses: the checker over clauses; the same queries",
        "s04_osi: which releases meet the OSI open-source AI definition's four freedoms and data information, as "
        "stated by OSI's own assessment where it exists (dated)",
        "s05_matrix: the release-component matrix (weights, code, data, training recipe, evals) by release",
        "s06_gap: open against closed best scores over time from a published tracker (cited, dated), and the "
        "months-behind estimate with its spread",
        "s07_debate: the arguments table, each side's strongest published evidence (no code output beyond the table)"],
       ["wrong: a licence-family checker approves a use the licence text forbids"],
       "The release decision: given a model, three candidate licences (typed clauses), two deployment scenarios and "
       "the debate's evidence, decide what each scenario may do under each licence, and what a staged release would "
       "change. Named result: the release-component matrix of the chosen release. Interview angles: is a model with "
       "public weights open source; what does an acceptable-use policy enforce. Roles research, applied, safety.",
       ["Licence texts as published: Llama 3/3.1/4 community licence (700M MAU clause, AUP), Gemma terms, Apache 2.0 "
        "releases (Mistral, Qwen, gpt-oss), MIT (DeepSeek-R1), OLMo (Apache 2.0 with data), Falcon licence",
        "OSI Open Source AI Definition 1.0 (28 Oct 2024) and its validated-models list",
        "NTIA report on dual-use foundation models with widely available weights (July 2024): recommendation",
        "Kapoor et al. 2024 'On the Societal Impact of Open Foundation Models' (arXiv 2403.07918)",
        "Solaiman et al. 2019 GPT-2 staged release report; Solaiman 2023 'The Gradient of Generative AI Release'",
        "Epoch AI or AI Index measurement of the open-closed gap (cited, dated)"],
       figures=["chart: best open against best closed score over time, one benchmark, cited",
                "schematic: the gradient of release, closed to fully open, with components"]),

    ch(7, "the-economics-of-compute", "The Economics of Compute", "lesson", 16, 8,
       "Two firms buy the same cluster. One writes it off over five years, the other over six, both as their filings "
       "say. The second reports a lower yearly cost for the same machines and the same work. Compute is the industry's "
       "largest expense, and how it is counted moves as much as what it costs.",
       ["Capital and its depreciation", "Owning, renting, reserving", "What a GPU-hour costs",
        "Utilisation decides", "What the filings show", "Contracts and backlog"],
       ["capital expenditure", "useful life (of hardware)", "total cost of ownership", "remaining performance obligation"],
       ["cost per token, amortised hardware cost (B10 ch. 24)", "utilisation, goodput (B10 ch. 9)",
        "useful utilisation (B8 ch. 17)", "FLOP (B5 ch. 12)",
        "data centre power and PUE (Book 7 ch. 26, reserved: recalled in a sentence, pointer)",
        "cost per run (Book 7 ch. 27, unwritten: this chapter gives the finance view; see the run file's sync)"],
       ["s01_capex: load capex.csv (firm, fiscal year, capital expenditure as filed, ledger): four hyperscalers' "
        "filed capex by year, from 10-K XBRL company facts read by hand",
        "s02_growth: year-on-year growth and the share of revenue (filed revenue rows)",
        "s03_life: load useful_life.csv (firm, server useful life, effective date, ledger): the changes as filed",
        "s04_depreciation: straight-line yearly cost of one cluster at 4, 5 and 6 years",
        "s05_margins: two firms' compute cost compared at their own lives (failure wrong: the same cluster looks cheaper)",
        "s06_tco: a GPU-hour's total cost of ownership from purchase, power, PUE, space, interest and life: "
        "invented round inputs plus ledgered ranges, said as such",
        "s07_breakeven: rent against own as utilisation varies; the break-even utilisation",
        "s08_rpo: remaining performance obligations as filed (cloud providers, a GPU cloud), and what they do not say"],
       ["wrong: comparing two firms' compute costs at different useful lives makes one look cheaper for the same "
        "machines"],
       "Rent or own: a lab needs a cluster for three years. With a purchase price range, a power price, PUE, a "
       "rental price (dated), a utilisation profile and a cost of capital, compute the TCO per useful GPU-hour of "
       "owning at 5 and 6 years and of renting, and the utilisation where they cross. Named result: the break-even "
       "utilisation. Interview angles: what does a GPU-hour cost; why can utilisation matter more than price. Roles "
       "infra, inference.",
       ["Microsoft, Alphabet, Amazon, Meta, Oracle 10-K: capital expenditures (purchases of property and equipment) "
        "FY2019-FY2025 from data.sec.gov companyfacts (XBRL), and stated server useful-life changes with dates",
        "CoreWeave S-1 (2025) and 10-K: contract structure, customer concentration, depreciation life, RPO",
        "NVIDIA 10-K: data center revenue by year (also used in ch. 8)",
        "GPU rental list prices (dated), reusing data/inference/gpus_2026-11.csv with fresh ledger rows",
        "Average US industrial electricity price (EIA) for the TCO; PUE values only from operators' own reports"],
       figures=["chart: filed capex by firm and year",
                "chart: TCO per useful GPU-hour against utilisation, own at 5 and 6 years against rent",
                "chart: yearly cost of one cluster under three useful lives"]),

    ch(8, "the-hardware-supply-chain", "The Hardware Supply Chain", "lesson", 15, 6,
       "Add up the market shares of the accelerator makers from three different reports and the total comes to 130 "
       "per cent: one counts units, one revenue, one only data-centre chips. Concentration is a real feature of this "
       "supply chain, and measuring it needs one basis at a time.",
       ["From design to rack", "Foundries and packaging", "Memory", "Power and siting", "Export controls",
        "Measuring concentration"],
       ["foundry", "advanced packaging", "Herfindahl-Hirschman index", "export control"],
       ["GPU, accelerator, TPU, GPU memory and memory bandwidth (Book 7 ch. 3-5, reserved: recall and pointer)",
        "data centres and power (Book 7 ch. 26, reserved)", "NVLink, InfiniBand (Book 7 ch. 21, reserved)",
        "capital expenditure (ch. 7)"],
       ["s01_chain: load supply.csv (stage, firm, basis, share or figure, period, ledger): the chain as a table",
        "s02_hhi: HHI per stage on one basis, with the share ranges",
        "s03_mixed: shares from different bases summed (failure wrong: totals over 100, an HHI that means nothing)",
        "s04_power: data-centre electricity estimates and projections (IEA, LBNL) as a table, with their stated ranges",
        "s05_site: power of a cluster from its accelerator count, TDP and PUE (recall Book 7), against a city's "
        "load (ledgered)",
        "s06_controls: the export-control rules as a dated table (rule, date, what it covers, status)"],
       ["wrong: shares from reports on different bases are combined, and the concentration index is meaningless"],
       "Where does the chain break: given stage shares on one basis, lead times and a disruption scenario at each "
       "stage, compute the HHI per stage, the share of output at risk and the months to recover. Named result: the "
       "binding stage. Interview angles: why is advanced packaging a bottleneck; how much power does a large training "
       "cluster draw. Roles infra, research.",
       ["TSMC annual report (2025): revenue by technology node and platform (HPC share)",
        "NVIDIA, AMD, Broadcom 10-K: data center segment revenue; Google TPU and Amazon Trainium from company pages",
        "HBM suppliers (SK hynix, Samsung, Micron): shares only from a named, dated market report or filings",
        "TSMC CoWoS capacity statements (earnings calls, dated)",
        "ASML annual report: EUV systems shipped (dated)",
        "IEA 'Energy and AI' (2025): data-centre electricity 2024 and 2030 projection",
        "LBNL 2024 United States Data Center Energy Usage Report: 2023 share of US electricity",
        "US BIS export-control rules on advanced computing (Oct 2022, Oct 2023, Dec 2024, Jan 2025 diffusion rule "
        "and its rescission, later rules to Nov 2026): Federal Register texts",
        "US DOJ/FTC merger guidelines (2023): HHI thresholds"],
       figures=["schematic: the chain from design to rack, with the firms at each stage (dated)",
                "chart: HHI by stage on a single basis",
                "chart: data-centre electricity estimates and projections with ranges"]),

    ch(9, "data-markets", "Data Markets", "lesson", 15, 6,
       "Three licensing deals are reported at sums that look comparable until their lengths are read: one covers a "
       "year, one five, one has no stated term. Data is now bought and sold, by publishers, platforms and vendors of "
       "human work, but very few prices are public, and those that are need reading with care.",
       ["Why data became a product", "Licensing deals", "Human-data vendors", "Environments and tasks for RL",
        "What a label costs", "What is public, and what is not"],
       ["data licensing agreement", "human-data vendor"],
       ["web crawl, opt-out signal, licence metadata, data provenance (B6 ch. 2)", "synthetic data (B6 ch. 7)",
        "rater guideline, inter-rater agreement, gold question, expert data (B9 ch. 12)",
        "task environment (B9 ch. 19)", "copyright and training data (ch. 14, forward)"],
       ["s01_deals: load deals.csv (licensor, licensee, announced, reported value, term, source kind, ledger): only "
        "deals with a filing or the parties' own statement; reported values flagged as reported",
        "s02_sum: a naive total of reported values (failure wrong: different terms and currencies)",
        "s03_annual: values annualised by stated term; rows without a term kept apart",
        "s04_labels: cost of a labelling project from items, raters per item, minutes per item, a wage range and "
        "a gold-question overhead (B9 ch. 12 recalled); invented inputs said as such",
        "s05_quality: how agreement targets change the cost (more raters per item), as a table",
        "s06_vendors: what the human-data vendors disclose about themselves (dated, equal treatment)"],
       ["wrong: summing reported deal values of different lengths gives a total that compares nothing"],
       "Buy, label or synthesise: a team needs 200,000 preference pairs of a stated quality. With a vendor's "
       "per-item price range, an in-house labelling cost model and a synthetic route at a stated audit rate (B9 "
       "ch. 13 recalled), compute each route's cost and its quality risk. Named result: the cost per usable pair. "
       "Interview angles: how would you price a dataset; what can go wrong with bought labels. Roles post-training, "
       "applied.",
       ["Reddit S-1 (2024): data licensing agreements, aggregate contract value and terms as filed",
        "Shutterstock 10-K: data, distribution and services revenue line",
        "Publisher deals announced by both parties (News Corp, Axel Springer, AP, Financial Times with OpenAI; "
        "others with other labs): equal treatment, only the parties' own statements or filings",
        "Meta's 2025 investment in Scale AI as stated by the companies",
        "Human-data vendors' own descriptions (Scale AI, Surge AI, Mercor, others): dated, no rumoured revenue",
        "InstructGPT paper (labeller counts), Llama 2 paper (number of human preference comparisons)"],
       figures=["chart: reported deals by year and kind of licensor, annualised where a term is stated",
                "chart: cost of a labelling project against target agreement"]),

    ch(10, "business-models", "Business Models", "lesson", 15, 7,
       "A subscription costs the same each month whoever holds it. Simulate a month of usage for ten thousand "
       "subscribers, and the average one is profitable at a margin that looks healthy, while the heaviest one per "
       "cent costs more than all the others' margin together. How a model is sold decides who carries that tail.",
       ["Selling tokens", "Selling seats", "Advertising", "Enterprise deployment", "Prices over time",
        "Gross margin and its tail"],
       ["usage-based pricing", "seat-based subscription", "gross margin", "run-rate revenue"],
       ["cost per token, blended token price, batch tier (B10 ch. 24)", "prompt caching (B10 ch. 12)",
        "ads and auctions (Book 15 ch. 19, unwritten: pointer)", "data science on an AI product (Book 15 ch. 26)"],
       ["s01_prices: load api_prices_history.csv (provider, model, launch date, input and output price at launch, "
        "ledger): launch prices from each provider's announcement, equal treatment",
        "s02_decline: price per unit of a fixed capability over time (from a cited tracker), its halving time",
        "s03_usage: a month of generated usage for 10,000 subscribers (lognormal, seeded, said as generated)",
        "s04_mean: margin of the average subscriber at a price and a cost per token (failure wrong: the mean hides it)",
        "s05_tail: margin by usage percentile; the share of cost from the top 1 per cent",
        "s06_caps: rate limits and tiers as the lever: margin under three caps",
        "s07_runrate: run-rate revenue against twelve months' revenue on a growing series (generated), and the "
        "statements labs and their investors publish (dated, as stated)"],
       ["wrong: the average subscriber's margin is positive while the tail makes the plan lose money"],
       "Price a plan: given a usage distribution, a cost per token with a cache-hit rate, and two prices, choose caps "
       "so that the 99th-percentile subscriber breaks even, and compute the margin and the share of users the caps "
       "touch. Named result: the break-even cap. Interview angles: why do API prices fall; usage-based or seats for an "
       "enterprise product. Roles applied, inference.",
       ["Launch-date list prices from each provider's own announcement or pricing page (dated), for several labs",
        "A cited measure of price decline at fixed capability (Epoch AI or a16z 'LLMflation' or AI Index): stated rate",
        "Microsoft earnings statements on AI revenue run-rate (dated, as stated)",
        "Revenue or run-rate statements made by labs themselves (OpenAI, Anthropic, others) or in filings; reported "
        "figures flagged as reported; no rumours",
        "Subscription prices of consumer plans (dated) from each provider's page"],
       figures=["chart: launch prices over time, log axis",
                "chart: margin by usage percentile at two prices",
                "chart: run-rate against trailing twelve months on a growing series"]),

    ch(11, "project-a-cost-model-of-a-training-run", "Project: A Cost Model of a Training Run", "project", 20, 10,
       "A report states that a model's final training run cost five and a half million dollars of rented GPU time, and "
       "says in the same paragraph that the figure excludes the research and experiments that came before. Repeated "
       "without that sentence, the number became a claim about what it costs to build such a model. This project "
       "builds the whole bill, says which lines come from the record and which are assumed, and shows which "
       "assumptions matter.",
       ["The goal and the acceptance test", "Stage 1: compute from the record", "Stage 2: GPU-hours and the final run",
        "Stage 3: the programme around it", "Stage 4: a year of serving", "Stage 5: sensitivity",
        "What this does not prove"],
       ["final-run cost", "programme cost", "sensitivity analysis (of a cost model)"],
       ["FLOP, 6PD (B5 ch. 12, B6 ch. 19)", "run plan, risk register (B6 ch. 24)", "cost per token (B10 ch. 24)",
        "total cost of ownership, useful life (ch. 7)", "training compute estimate (ch. 4)",
        "Monte Carlo estimate (B1 ch. 20)"],
       ["s01_record: a public run's stated numbers (DeepSeek-V3: tokens, active parameters, GPU-hours, price) "
        "into lab.costmodel.TrainingRun; acceptance test written first",
        "s02_flops: compute from 6 x active P x D against the report's GPU-hours: implied utilisation",
        "s03_final: final-run cost at the stated price; matches the report's figure",
        "s04_programme: the same number presented as the cost of the model (failure wrong); programme cost with "
        "ablations, failed runs, data and staff as stated ranges, each line marked record or assumed",
        "s05_second: the same model for a second public run (Llama 3.1 405B, stated GPU-hours, a rental price range)",
        "s06_serving: a year of serving from a generated demand curve and B10's cost-per-token formula",
        "s07_ratio: serving against training over a model's life at three demand levels",
        "s08_tornado: one-at-a-time sensitivity of programme cost to each assumption",
        "s09_mc: a Monte Carlo over the assumed ranges: median and P10-P90 of programme cost",
        "s10_acceptance: the acceptance test: reproduces both reports' stated final-run figures to the cent of their "
        "rounding; the mutant (total instead of active parameters) fails it"],
       ["wrong: the final-run cost reported as the cost of the model",
        "wrong: total parameters of a mixture of experts in the compute line (the mutant the acceptance test catches)"],
       "The full bill of a model: for a hypothetical 2027 run defined by a compute budget, a price-performance "
       "trend (ch. 4) and the programme multipliers of this project, compute final-run and programme cost, the year "
       "of serving at two demand levels, and the line items that move the total most. Named result: the programme "
       "multiplier with its interval. Interview angles: estimate the cost of training a frontier model; why are public "
       "cost figures hard to compare. Roles pretraining, infra, research.",
       ["DeepSeek-V3 technical report (arXiv 2412.19437): 2.788M H800 GPU-hours, $2 per GPU-hour, $5.576M, and the "
        "stated exclusion of prior research and ablations",
        "Llama 3 herd paper (arXiv 2407.21783) and Llama 3.1 model card: GPU-hours by model, power, location-based "
        "emissions",
        "Rental price ranges (dated), from providers' list pages",
        "Any lab's own statement of total model cost, equal treatment, flagged as stated",
        "AI Index estimated training costs (cited as their estimate)"],
       figures=["chart: tornado of programme cost against each assumption",
                "chart: Monte Carlo distribution of programme cost with P10, P50, P90",
                "chart: cumulative cost over a model's life, training then serving at three demand levels",
                "schematic: the bill as nested boxes, final run inside programme"],
       lab=["lab/costmodel.py (written whole before this chapter, taught as it stands): TrainingRun(params, tokens, "
            "active_params=None, stated_flops=None, gpu_hours=None, price_per_gpu_hour=None); run_flops(run, "
            "rule='6PD') -> float; implied_utilisation(run, peak_flops) -> float; final_run_cost(run, price) -> float; "
            "Programme(final, lines: dict[str, (low, base, high, source)]); programme_cost(prog, at='base') -> float; "
            "serving_year(demand_tokens_per_day, cost_per_million) -> float; tornado(fn, base, ranges) -> list[dict]; "
            "monte_carlo(fn, ranges, n=10000, seed=0) -> np.ndarray. Pure Python and NumPy, no network"],
       data="the stated numbers of two public runs (ledgered); generated demand curves (seeded); no download"),
]

# ---------------------------------------------------------------------------------------------------------------------
# Part III: The rules. Law stated neutrally, dated, no legal advice. Code only where the rules carry numbers or dates.
# ---------------------------------------------------------------------------------------------------------------------
PART_RULES = [
    ch(12, "the-eu-ai-act", "The EU AI Act", "lesson", 15, 5,
       "The Act was published in the Official Journal on 12 July 2024 and entered into force on 1 August. A table "
       "that counts its deadlines from the publication date puts every one of them twenty days early. A regulation "
       "with staged dates, delegated thresholds and guidelines published later is read one dated text at a time.",
       ["How the Act is built", "Risk tiers", "General-purpose AI models", "The compute presumption",
        "Who is a provider", "Dates, guidelines and codes"],
       ["prohibited AI practice", "high-risk AI system", "general-purpose AI model",
        "general-purpose AI model with systemic risk", "provider (AI Act)", "deployer (AI Act)",
        "training-compute threshold"],
       ["training compute estimate (ch. 4)", "FLOP (B5 ch. 12)", "model card (B6 ch. 17)",
        "frontier safety frameworks (B18 ch. 13, this run: pointer)", "copyright and opt-outs (ch. 14, forward)"],
       ["s01_dates: load ai_act_dates.csv (provision, applies from, article, ledger); days from entry into force",
        "s02_wrong_origin: the same table counted from publication (failure wrong: every date early)",
        "s03_threshold: ch. 4's models against the 10^25 FLOP presumption, with stated compute only",
        "s04_estimate: the Commission guidelines' estimation methods applied to a stated configuration; the band "
        "between methods",
        "s05_status: amendments and proposals after 2024 (dated table: proposal, date, status as of the writing date)"],
       ["wrong: application dates counted from publication instead of entry into force"],
       "A model and the Act: given a model's stated training configuration, its release plan and its intended uses, "
       "determine which obligations the text attaches to it as written (as a reading exercise, not advice), when "
       "each applies, and how far its estimated compute sits from the presumption under each estimation method. "
       "Named result: the compute margin to the presumption. Interview angles: what does the Act require of a "
       "general-purpose model provider; why a compute threshold. Roles safety, research, applied.",
       ["Regulation (EU) 2024/1689 text (EUR-Lex / publications.europa.eu CELEX 32024R1689): Articles 3, 5, 6, 50-56, "
        "113, Annex III, Annex XIII; OJ date 12 July 2024; entry into force 1 Aug 2024",
        "Commission guidelines on the scope of GPAI obligations (July 2025): 10^23 indicative criterion, estimation "
        "methods",
        "General-Purpose AI Code of Practice (10 July 2025): chapters; signatories as published (dated)",
        "Digital omnibus proposal (Nov 2025) and its legislative status as of Nov 2026: changes to dates",
        "AI Office establishment decision (Jan 2024)"],
       figures=["schematic: the four risk tiers and the GPAI track, with articles",
                "schematic: timeline of application dates, as of the writing date",
                "chart: ch. 4's stated compute against the 10^25 presumption, log axis"]),

    ch(13, "regulation-elsewhere", "Regulation Elsewhere", "lesson", 15, 5,
       "Three laws use a training-compute threshold of the same order. One counts the final run, one adds a revenue "
       "condition, one was revoked before it was ever applied. A list of models 'covered by' each looks comparable "
       "and is not. This chapter states what each jurisdiction's texts say, with dates, and compares only like with "
       "like.",
       ["The United States: federal", "The United States: states", "The United Kingdom", "China",
        "Other jurisdictions", "International agreements"],
       ["algorithm filing", "frontier developer (statutory)"],
       ["general-purpose AI model, training-compute threshold (ch. 12)", "export control (ch. 8)",
        "frontier safety frameworks (B18 ch. 13)", "AI safety institute (ch. 16, forward)"],
       ["s01_instruments: load instruments.csv (jurisdiction, instrument, kind, date, status as of, ledger)",
        "s02_thresholds: every numeric threshold with its unit and conditions",
        "s03_compare: models covered under each instrument by compute alone (failure wrong: conditions ignored)",
        "s04_conditions: the same with every condition; the sets that differ",
        "s05_timeline: instruments by date and status, chart data"],
       ["wrong: comparing laws by their compute numbers alone counts models a law does not cover"],
       "One model, five rulebooks: for one hypothetical developer and model (stated revenue, compute, release, "
       "markets), tabulate which texts attach duties as written, as of a date, with each condition checked, and "
       "which differences come from definitions rather than numbers. Named result: the coverage table. Interview "
       "angles: compare the EU and US approaches; what is an algorithm filing. Roles safety, applied.",
       ["US: Executive Order 14110 (Oct 2023, 10^26 reporting threshold) and its revocation by EO 14148 (Jan 2025); "
        "EO 14179; America's AI Action Plan (July 2025); later federal orders to Nov 2026 (Federal Register)",
        "California SB 53 (Transparency in Frontier AI Act, 2025): definitions (frontier developer, 10^26, revenue)",
        "New York RAISE Act: text and status as of Nov 2026; Colorado AI Act (SB 24-205) and its delays",
        "UK: AI Security Institute; pro-innovation white paper (2023); status of any AI bill as of Nov 2026",
        "China: Interim Measures for Generative AI Services (2023); algorithm recommendation provisions (2022) and "
        "filing; deep synthesis provisions (2023); labelling measures (effective 1 Sept 2025)",
        "Japan AI Promotion Act (2025); Korea AI Basic Act (effective Jan 2026); Canada AIDA (died 2025); Brazil bill",
        "Council of Europe Framework Convention on AI (2024); Bletchley Declaration (Nov 2023); Seoul (May 2024); "
        "Paris AI Action Summit (Feb 2025); later summits"],
       figures=["schematic: timeline of instruments by jurisdiction with status (dated)",
                "chart: numeric thresholds by instrument, log axis, with conditions annotated"]),

    ch(14, "copyright-and-training-data", "Copyright and Training Data", "lesson", 16, 5,
       "A table of lawsuits against AI developers, one row per complaint, shows dozens of cases. Several of them were "
       "consolidated into one proceeding before one judge in 2025, and are now decided together. Counting them is the "
       "first lesson of this chapter: the law moves through rulings in particular cases, and the record must be read "
       "case by case, as of a date.",
       ["The questions", "Training as copying", "Outputs that resemble inputs", "Exceptions and opt-outs",
        "The cases", "What is settled, and what is not"],
       ["fair use", "text and data mining exception", "substantial similarity"],
       ["web crawl, opt-out signal, licence metadata, data provenance (B6 ch. 2)", "memorisation (B3 ch. 27)",
        "training-data extraction, membership inference (B18 ch. 11, this run: pointer)",
        "data licensing agreement (ch. 9)", "image generation (Books 12-13, unwritten: pointer)"],
       ["s01_cases: load cases.csv (case, court, filed, parties' kind, claims, consolidated into, last ruling, "
        "ruling date, status as of, ledger)",
        "s02_naive: cases per year and per defendant, one row per complaint (failure wrong: consolidated cases "
        "counted many times)",
        "s03_proceedings: counts by proceeding after following 'consolidated into'",
        "s04_rulings: rulings by question (training, outputs, acquisition, DMCA 1202) and holding, as stated",
        "s05_timeline: chart data of filings and rulings by month"],
       ["wrong: counting complaints instead of proceedings double counts consolidated cases"],
       "Read the record: given five ruling summaries (typed from the opinions' own words, ledgered), sort each "
       "holding by question (acquisition, training, outputs), jurisdiction and procedural stage, and state what a "
       "later court is and is not bound by. Named result: the holdings matrix as of a date. Interview angles: what "
       "is the difference between the training and output questions; what does an opt-out do in the EU. Roles "
       "applied, research.",
       ["17 U.S.C. sec. 107 (fair use factors); Campbell v. Acuff-Rose (1994); Warhol v. Goldsmith (2023)",
        "Authors Guild v. Google (2d Cir. 2015)",
        "Thomson Reuters v. Ross Intelligence (D. Del., Feb 2025) and appeal status",
        "Bartz v. Anthropic (N.D. Cal., June 2025 order; class settlement 2025) and status",
        "Kadrey v. Meta (N.D. Cal., June 2025 order) and status",
        "The New York Times v. Microsoft and OpenAI; In re OpenAI Copyright Infringement Litigation (MDL, S.D.N.Y., "
        "2025) and status",
        "Getty Images v. Stability AI (UK High Court, Nov 2025) and Getty v. Stability (D. Del.); GEMA v. OpenAI "
        "(Munich Regional Court, Nov 2025); Disney and Universal v. Midjourney (2025); later cases to Nov 2026",
        "EU DSM Directive 2019/790 Art. 3 and 4 (TDM, opt-out); AI Act Art. 53(1)(c); Japan Copyright Act Art. 30-4; "
        "UK CDPA s. 29A and the UK consultation (Dec 2024) outcome",
        "US Copyright Office report on copyright and AI, Part 3 (pre-publication, May 2025)",
        "Court records via CourtListener RECAP dockets and the courts' own opinion pages; equal treatment of "
        "defendants"],
       figures=["chart: filings and rulings by month, complaints against proceedings",
                "schematic: the three questions (acquisition, training, outputs) with the rulings placed on each"]),

    ch(15, "privacy-and-liability", "Privacy and Liability", "lesson", 15, 4,
       "A chatbot on an airline's website told a customer he could claim a bereavement fare after travelling. The "
       "airline argued that the chatbot was a separate entity responsible for its own words. The tribunal disagreed. "
       "Who answers for a model's output, and what happens to personal data inside a model, are being decided one "
       "proceeding at a time.",
       ["Personal data in training", "Personal data in outputs", "Rights of the people in the data",
        "Who answers for an output", "Product liability", "The record so far"],
       ["right to erasure", "product liability", "intermediary liability"],
       ["personal data, PII detector, scrubbing (B6 ch. 8)", "memorisation (B3 ch. 27)",
        "membership inference, differential privacy (B18 ch. 11-12, this run: pointer)",
        "monitoring with privacy limits (B18 ch. 6)", "hallucination and knowledge cutoff (B5 ch. 27)"],
       ["s01_actions: load enforcement.csv (authority or court, party, date, question, outcome, status as of, ledger)",
        "s02_by_question: actions by question (lawful basis, accuracy, transparency, minors, liability) and outcome",
        "s03_stale: a status column without an 'as of' date reports a ruling later reversed (failure wrong, on our "
        "own table's first version)",
        "s04_timeline: chart data"],
       ["wrong: a status recorded without its date reports a decision that was later changed"],
       "The erasure request: a person asks a model provider to erase their data. Given the texts (GDPR Art. 17, "
       "EDPB Opinion 28/2024's tests), the technical options (B6 scrubbing, retraining, output filters, recalled) "
       "and their costs from ch. 11's model, tabulate what each option does and does not achieve. Named result: the "
       "cost per erasure of each option. Interview angles: can a model 'contain' personal data; who is liable for a "
       "chatbot's statement. Roles applied, safety.",
       ["GDPR Art. 4(1), 6, 17, 21, 22 (EUR-Lex); EDPB Opinion 28/2024 on AI models (Dec 2024)",
        "Italian Garante decisions on OpenAI (2023 limitation; Dec 2024 fine) and DeepSeek (Jan 2025), as published",
        "Irish DPC actions on training with users' data (equal treatment of firms), as published",
        "Moffatt v. Air Canada, 2024 BCCRT 149 (Feb 2024)",
        "Walters v. OpenAI (Gwinnett County Superior Court, May 2025 ruling)",
        "EU Product Liability Directive 2024/2853 (software as product); withdrawal of the AI Liability Directive "
        "proposal (2025)",
        "47 U.S.C. sec. 230(c) text; any appellate ruling on its application to generated output, as of Nov 2026"],
       figures=["chart: actions by question and outcome", "schematic: the chain of parties from developer to user, "
                "with where each regime places duties"]),

    ch(16, "standards-and-voluntary-commitments", "Standards and Voluntary Commitments", "lesson", 15, 6,
       "A script checks whether each published system card has a section on dangerous-capability evaluations by "
       "looking for the heading. It marks one card as having the section; the section says the evaluation was not "
       "run. Self-reporting is most of what the public sees of a frontier model's testing, and reading it is a skill.",
       ["Cards: what they hold", "Management-system standards", "Voluntary commitments",
        "Evaluations by third parties", "AI safety institutes", "Reading a system card"],
       ["system card", "management system standard", "voluntary commitment", "third-party evaluation",
        "AI safety institute"],
       ["model card (B6 ch. 17)", "behaviour specification (B9 ch. 23)",
        "red-teaming, frontier safety frameworks, dangerous-capability evaluations (B18 ch. 5, 13, 14, this run: "
        "pointers; this chapter does not compare frameworks)", "benchmark design, contamination (B11 ch. 4-5)"],
       ["s01_cards: load cards.csv (release, organisation, date, sections present as read, evals reported, external "
        "testers named, ledger): one row per card, several labs, equal sampling rule",
        "s02_headings: a heading-based check (failure wrong: a heading present, the content says not evaluated)",
        "s03_content: the coverage matrix from the typed content fields",
        "s04_commitments: the 2023 and 2024 commitments' items against what cards report (as read, dated)",
        "s05_third: published third-party evaluations (AISI/CAISI joint reports, METR, others) as a table",
        "s06_iso: ISO/IEC 42001 and NIST AI RMF structures as tables (functions, clauses) to show what a "
        "management-system standard asks"],
       ["wrong: a heading search reports an evaluation that the card says was not run"],
       "Audit a card: given a (constructed) system card's sections and claims, and the commitments it cites, list "
       "which claims are checkable, which are stated without evidence, and which external tests are named. Named "
       "result: the checkable-claim share. Interview angles: what should a system card contain; what does third-party "
       "evaluation add. Roles safety, evals.",
       ["Mitchell et al. 2019 Model Cards for Model Reporting (recalled from B6); Gebru et al. Datasheets for Datasets",
        "System cards of several labs' releases (OpenAI, Anthropic, Google DeepMind, Meta, xAI, others): sampled by "
        "the same rule, read and typed",
        "White House voluntary commitments (July 2023); Frontier AI Safety Commitments (Seoul, May 2024)",
        "NIST AI RMF 1.0 (Jan 2023) and Generative AI Profile (July 2024); ISO/IEC 42001:2023 (scope from ISO page)",
        "UK AISI and US CAISI (renamed 2025) published evaluation reports; METR reports; their stated methods",
        "International network of AI safety institutes (Nov 2024) as stated"],
       figures=["chart: coverage matrix of system cards by section (heatmap)",
                "schematic: who tests what before release: developer, third party, institute"]),
]

# ---------------------------------------------------------------------------------------------------------------------
# Part IV: Careers. Postings are read one at a time from labs' public pages and typed into a small table, the same
# number per lab; the coverage audit's counts (sources/COVERAGE_AUDIT.md, 2026-11-05) are our own derived table. No
# individual, no interview question from a firm, nothing about the user.
# ---------------------------------------------------------------------------------------------------------------------
PART_CAREERS = [
    ch(17, "the-map-of-roles", "The Map of Roles", "lesson", 16, 7,
       "A keyword count over job postings finds reinforcement learning in nearly every engineering posting of one "
       "lab. The match was on the two letters 'rl', which also occur in 'world' and 'URL'. Public postings are the best "
       "evidence of what labs hire for, and counting them is a measurement with its own bugs.",
       ["Reading a posting", "Role families", "What the postings ask for", "Where each book applies",
        "What postings do not say"],
       ["role family", "required qualification", "preferred qualification"],
       ["the coverage audit's method and counts (sources/COVERAGE_AUDIT.md, 2026-11-05: prose, not a term)",
        "the reading paths (OUTLINE.md)"],
       ["s01_postings: load postings.csv (lab, title, role family as stated, requirement lines typed, posted range "
        "if any, location, date read, ledger): the same number of postings per lab",
        "s02_substring: case-insensitive substring keywords (failure wrong: 'rl' in 'world')",
        "s03_words: word-boundary patterns; counts per role family",
        "s04_audit: the audit's 208-posting counts beside ours; where a small hand sample agrees and disagrees",
        "s05_required: required against preferred, per family",
        "s06_books: each family's keywords mapped to the series' books (the outline as data, our own)",
        "s07_matrix: role family by book coverage matrix, chart data"],
       ["wrong: substring keyword matching counts 'rl' inside ordinary words"],
       "Build the map: given 30 typed requirement lists in five families, compute each family's keyword profile, "
       "the distance between families, and which books cover each family's required lines. Named result: the "
       "family-to-book coverage table. Interview angles: what is the difference between a research scientist and a "
       "research engineer at a lab; read this posting. Roles research, applied.",
       ["Each posting read on the lab's own careers page or public board (Greenhouse, Ashby, Google Careers), URL and "
        "date per row; same count per lab (Anthropic, OpenAI, Google DeepMind, Meta, xAI, Mistral, Cohere; big-tech "
        "AI groups where reachable)",
        "The coverage audit's method, counts and known weaknesses (own file)",
        "Titles such as 'Member of Technical Staff' as used in postings (dated)"],
       figures=["chart: keyword share by role family (word-boundary counts)",
                "chart: role family by book coverage (heatmap)"]),

    ch(18, "research-scientist", "Research Scientist", "lesson", 15, 5,
       "Count the postings for research scientists that require a doctorate, and the share depends on one regular "
       "expression: whether 'PhD or equivalent experience' and 'PhD preferred' count as required. The work of a "
       "research scientist is to produce new findings and show them to be true; the evidence of that is mostly "
       "public, which makes the role unusually legible from outside.",
       ["What the work is", "What the postings ask", "Publication and its venues", "Evidence hiring looks for",
        "Alternatives to the role"],
       ["research scientist", "publication record"],
       ["role family, required and preferred qualification (ch. 17)", "reproducing a paper, writing a paper, choosing "
        "problems, automated AI research (B11 ch. 24-27, this run)", "paper file format (this series)"],
       ["s01_rs: research-scientist rows of postings.csv; requirement lines",
        "s02_phd: a 'PhD' regex counts preferred and equivalent-experience lines as required (failure wrong)",
        "s03_phd_fixed: three categories (required, preferred, equivalent accepted), per lab",
        "s04_venues: conference submissions and acceptances by year (NeurIPS, ICML, ICLR official statistics, typed)",
        "s05_review: acceptance rate and the reviewer load per paper over time"],
       ["wrong: a regular expression counts 'PhD preferred' as a requirement"],
       "The publication arithmetic: given venue statistics, an acceptance rate, a review-noise model (generated, "
       "after the published NeurIPS consistency experiments, recalled with ledger rows) and a researcher's time per "
       "paper, compute the expected accepted papers per year and the probability that a good paper is rejected twice. "
       "Named result: the rejection-twice probability. Interview angles: describe a research project you would run "
       "in six months; how do you know a result is real. Roles research.",
       ["NeurIPS, ICML, ICLR submission and acceptance counts by year (official blogs or proceedings pages)",
        "NeurIPS 2014 and 2021 consistency experiments (Cortes and Lawrence; Beygelzimer et al.): stated rates",
        "Postings as in ch. 17"],
       figures=["chart: submissions and acceptance rate by venue and year",
                "chart: PhD required, preferred and equivalent by lab (counts)"]),

    ch(19, "research-engineer", "Research Engineer", "lesson", 15, 5,
       "Classify postings by title, and every 'Member of Technical Staff' lands in one bucket, though some of them "
       "train models and others build the cluster they train on. Research engineering is where most of a lab's "
       "people work: pretraining, post-training and evaluation, each with its own daily work and its own books in "
       "this series.",
       ["Pretraining teams", "Post-training teams", "Evaluation teams", "What the postings ask",
        "The daily work, from public accounts"],
       ["research engineer"],
       ["role family (ch. 17)", "pretraining run, scaling law (B6)", "RLHF, task environment (B9)",
        "eval harness (B11 ch. 8)", "experiment tracking (B8 ch. 22)"],
       ["s01_titles: classify postings by title (failure wrong: one title, several families)",
        "s02_text: classify by requirement lines with team keywords; the confusion table against title",
        "s03_teams: pretraining, post-training and evals profiles",
        "s04_books: each team's lines against the series' chapters",
        "s05_gaps: lines no book covers (honest list)"],
       ["wrong: classifying by title puts different jobs in one bucket"],
       "Read three postings: given three typed postings with the same title, classify each by its lines, list what a "
       "candidate would have to show for each, and map each line to a project of this series. Named result: the "
       "per-posting coverage share. Interview angles: debug this training curve; what would you change first to make "
       "this run faster. Roles pretraining, post-training, evals.",
       ["Postings as in ch. 17", "Labs' own public descriptions of team structure (engineering blogs, dated, equal "
        "treatment)"],
       figures=["chart: confusion table of title against text classification",
                "chart: share of requirement lines by team and topic"]),

    ch(20, "infrastructure-kernels-and-inference-engineers", "Infrastructure, Kernels and Inference Engineers",
       "lesson", 15, 5,
       "Map the requirements of kernel-engineering postings to this series by keyword, and Book 7 seems to cover none "
       "of them: the postings say 'CUDA', 'Triton' and 'performance', and the outline says 'kernels' and 'GPU tier'. "
       "Systems roles are the widest door into a lab from outside machine learning, and their vocabulary is not the "
       "vocabulary of research.",
       ["Infrastructure and research platforms", "Kernels and compilers", "Inference and serving",
        "Paths from systems work", "What the postings ask"],
       ["infrastructure engineer", "kernel engineer", "inference engineer"],
       ["research platform (B8 ch. 26)", "serving engine (B10 ch. 16)", "CUDA, Triton, roofline (Book 7, reserved)",
        "Kubernetes, scheduling (B8 ch. 16-17)", "role family (ch. 17)"],
       ["s01_systems: systems rows of postings.csv",
        "s02_keywords: keyword mapping to the outline (failure wrong: synonyms miss)",
        "s03_synonyms: a small synonym table, typed, and the corrected mapping",
        "s04_languages: languages and tools required (C++, Rust, CUDA, Python) by family",
        "s05_occupation: national occupational statistics for software developers and for computer and information "
        "research scientists (BLS OEWS, read from the page, dated; medians and percentiles of occupations, no "
        "individual)"],
       ["wrong: keyword mapping without synonyms misses the book that covers the posting"],
       "From systems to a lab: for a systems engineer with stated experience, list the postings' lines already met, "
       "those met by one book of this series, and those needing a project; estimate hours from the series' own "
       "chapter budgets. Named result: hours to cover each family. Interview angles: why is decode memory-bound; "
       "design a scheduler for a shared training cluster. Roles infra, inference.",
       ["Postings as in ch. 17", "BLS OEWS May 2025 national estimates for SOC 15-1252 and 15-1221 (read via the "
        "page or its archived copy; no bulk file)"],
       figures=["chart: languages and tools by systems family",
                "chart: occupation wage percentiles, two occupations (dated, official statistics)"]),

    ch(21, "applied-ai-and-data-science", "Applied AI and Data Science", "lesson", 15, 5,
       "Two posted salary ranges for the same title differ by a third. One is for San Francisco, the other for a "
       "different state, and pay-transparency laws make each posting state the range for its own location. Applied "
       "roles sit between a model and its users, and their postings are the most varied of all.",
       ["Applied AI engineers", "Forward-deployed and solutions roles", "Data scientists on AI products",
        "Product roles", "What the postings ask"],
       ["applied AI engineer", "forward-deployed engineer"],
       ["working with customers, measuring impact (B16 ch. 26-27, this run)", "data science on an AI product "
        "(Book 15 ch. 26, unwritten: pointer)", "A/B tests (Book 15 ch. 22)", "role family (ch. 17)"],
       ["s01_applied: applied rows of postings.csv",
        "s02_profiles: requirement profiles of the applied families against the research families",
        "s03_ranges: posted ranges compared across postings (failure wrong: locations differ)",
        "s04_by_location: ranges compared within one location only, with the pay-transparency rule that made them "
        "public (dated)",
        "s05_books: applied lines against Books 5, 11, 15, 16"],
       ["wrong: posted pay ranges compared across locations"],
       "Design a week: given the applied postings' lines, build the profile of a forward-deployed engineer's week "
       "(customer time, building, evals) from the lines' shares, and test it against two posted descriptions. Named "
       "result: the profile's share of time on evaluation. Interview angles: a customer says the model is wrong; what "
       "do you do. Roles applied.",
       ["Postings as in ch. 17", "California Labor Code sec. 432.3 and New York Labor Law sec. 194-b "
        "(pay-transparency requirements), Colorado Equal Pay for Equal Work Act: texts and dates",
        "Labs' own descriptions of forward-deployed or applied roles (dated, equal treatment)"],
       figures=["chart: requirement profiles, applied against research families",
                "chart: posted ranges within one location by family (dated)"]),

    ch(22, "building-a-public-record", "Building a Public Record", "lesson", 15, 7,
       "Run a script over every project folder of this series and ask what a reviewer would check: a README, tests, "
       "results with their seeds, a licence. The first version counts test files and reports every project as tested. "
       "Two of the folders it passed have tests that fail on a clean checkout. A public record is evidence only if "
       "someone else can rerun it.",
       ["What counts as evidence", "Reproductions", "Open-source contributions", "Writing",
        "Auditing your own record", "What a record cannot show"],
       ["public record (of work)", "portfolio project"],
       ["reproducing a paper (B11 ch. 24), writing a paper (B11 ch. 25), full paper reproduction (B11 ch. 28)",
        "rerun test, run manifest (B6 ch. 17)", "experiment tracking, lineage (B8 ch. 22)"],
       ["s01_inventory: list this repository's project chapters (folders under code/, our own) with their files",
        "s02_count: an audit that counts README, tests, outputs, seeds (failure wrong: test files counted, not run)",
        "s03_run: the audit runs each project's fast tests in a clean temporary copy, one at a time, bounded",
        "s04_seeds: does each result state its seed and its machine; read from the captured outputs",
        "s05_score: an evidence score per project, its components shown",
        "s06_reproduction: what a reproduction report must state (B11 recalled), checked on one of our own chapters",
        "s07_limits: what the audit cannot see (quality of ideas, collaboration), listed, not scored"],
       ["wrong: an audit that counts test files reports projects as tested whose tests fail"],
       "Grade a record: given five described public projects (invented, with stated artefacts), score each on "
       "rerunnability, clarity and scope with the chapter's audit, and say which one a reviewer can verify in an "
       "hour. Named result: the verifiable-in-an-hour set. Interview angles: walk me through a project you are proud "
       "of; how would I reproduce it. Roles research, applied.",
       ["Open-source contribution norms from major projects' CONTRIBUTING files (PyTorch, Hugging Face): dated",
        "Reproducibility checklists (NeurIPS paper checklist; ML Reproducibility Challenge): their items",
        "No individual's record is described; no hiring claim attributed to a lab without its own statement"],
       figures=["chart: evidence score components by project (this repository)",
                "schematic: from a result to a record a stranger can rerun"],
       data="this repository's own code/ folders, read and run in a temporary copy; no download"),

    ch(23, "choosing-a-team", "Choosing a Team", "lesson", 15, 7,
       "Two offers state the same annual total. One is mostly salary; the other is mostly an equity grant that vests "
       "over four years after a one-year cliff, in a company whose shares cannot be sold. Leave after eleven months and "
       "the second pays its salary only. Compensation is a structure before it is a number.",
       ["What to ask a team", "How pay is structured", "Equity in public and private companies",
        "Vesting, cliffs and refreshes", "What public data shows", "Comparing offers honestly"],
       ["total compensation", "equity grant", "vesting schedule", "vesting cliff", "tender offer"],
       ["posted ranges, pay-transparency laws (ch. 21)", "Monte Carlo estimate (B1 ch. 20)",
        "occupational statistics (ch. 20)"],
       ["s01_offer: an offer as data (salary, grant, schedule, cliff, refresh rule): invented numbers, said as such",
        "s02_headline: the headline annual total (failure wrong: ignores the cliff and liquidity)",
        "s03_by_month: value received by month of leaving, both offers",
        "s04_price_paths: equity value under generated share-price paths (seeded): median and P10-P90",
        "s05_liquidity: private equity with a tender-offer probability and a discount (stated as assumptions)",
        "s06_public: what public filings say about equity plans (vesting terms in 10-K equity notes, several firms), "
        "and posted ranges (dated), no individual's pay",
        "s07_questions: the questions-to-ask list as a table with what each answer reveals (no code output beyond it)"],
       ["wrong: a headline annual total ignores the vesting cliff and the liquidity of private equity"],
       "Compare three offers: given three invented offers with salary, grants, schedules, refresh rules and "
       "liquidity assumptions, compute received value by month of leaving, the expected value under price paths and "
       "the value at the 10th percentile. Named result: the leaving month at which the ranking changes. Interview "
       "angles: none from firms; questions to ask a team, as a candidate. Roles research, applied.",
       ["10-K equity compensation notes (vesting periods) for several public firms (NVIDIA, Alphabet, Meta, Microsoft)",
        "Tender offers for private AI companies only as stated by the company or in filings (dated)",
        "Posted ranges as in ch. 21",
        "No individual's pay; no executive compensation; no pay attributed to a named employee"],
       figures=["chart: value received by month of leaving, two offers",
                "chart: equity value distribution under price paths with P10, P50, P90"]),

    ch(24, "project-your-portfolio-plan", "Project: Your Portfolio Plan", "project", 20, 9,
       "A planner picks projects from this series to cover the requirement lines of a target role, greedily, one at "
       "a time. Its plan covers every keyword and takes five hundred hours, and two of its projects teach the same "
       "thing. This project builds a planner that knows what a project proves, how long it takes, and when to stop.",
       ["The goal and the acceptance test", "Stage 1: the series as data", "Stage 2: a target role",
        "Stage 3: a greedy plan", "Stage 4: a plan with a budget", "Stage 5: the plan as a public record",
        "What this does not prove"],
       ["portfolio plan", "coverage (of a role)"],
       ["every project of the series (prose pointers only, by book and chapter number from the outline)",
        "role family, required qualification (ch. 17)", "public record, portfolio project (ch. 22)",
        "greedy algorithms, knapsack (B2 ch. 1 search recalled; interview Book 22 ch. 9 for algorithms)"],
       ["s01_series: the 70 projects of the series as a table, read from outline/*.md (our own text): book, "
        "chapter, title, page budget, topics",
        "s02_hours: hours per project from page budgets and a stated rate; ranges",
        "s03_target: a target role's required lines from ch. 17's table",
        "s04_cover: which projects cover which lines (typed mapping, reviewed)",
        "s05_greedy: greedy cover (failure wrong: redundant projects, no budget)",
        "s06_budget: a budgeted cover by integer programming on a small instance (exhaustive or branch and bound)",
        "s07_marginal: marginal coverage per hour; where to stop",
        "s08_plan: the plan as a dated document with milestones and what each artefact proves",
        "s09_acceptance: the acceptance test: every required line covered or listed as uncovered; the greedy mutant "
        "fails the budget"],
       ["wrong: a greedy cover meets every keyword with redundant projects and no time budget"],
       "Plan for a role: choose one of five role families, a budget of hours and a deadline, and build the plan with "
       "the chapter's planner; report coverage, hours, the lines left uncovered and the first milestone. Named "
       "result: coverage per hundred hours. Interview angles: none from firms; how to describe a plan's evidence. "
       "Roles research, pretraining, post-training, inference, infra, evals, safety, applied.",
       ["Project chapters and page budgets from outline/*.md (own text)",
        "Role requirement lines from ch. 17's table (ledgered postings)"],
       figures=["chart: coverage against hours, greedy against budgeted",
                "schematic: the plan as a timeline of projects and milestones"],
       data="the outline (our own text) and ch. 17's typed postings; no download"),
]

PARTS = [("part.ind.history", PART_HISTORY), ("part.ind.field", PART_FIELD), ("part.ind.rules", PART_RULES),
         ("part.ind.careers", PART_CAREERS)]
