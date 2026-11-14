"""Phase A briefs of One Artificial Intelligence Book 18, Safeguards, Security and Privacy. Read by tools/make_briefs.py.

The second half of the old Book 17, split on 2026-11-13: Part I (ch. 1-7) and Part II (ch. 8-15), numbered from 1.
What a step prints decides what the chapter says: every expected result below is a plan. Numbers marked "Phase A
scratch" come from throwaway runs on 2026-11-13 (one thread, nice 19, idle laptop), in
<scratch>/safeguards/calib_*.py, never from a captured step. Facts are leads until a ledger row says otherwise; no arXiv
id below has been checked yet.

HAZARDS (run file, binding). Every attack runs on our own tiny model, our own agent and our own toy sandbox. Harmful
requests are harmless stand-ins: Book 9's sealed box (lab.refusal), and a fake secret, the vault code, a canary string
with no meaning outside this book. No real jailbreak string, no exploit of a real product, no biological, chemical or
cyber content. Dangerous-capability evaluation (ch. 14) is method only, on harmless proxy tasks. Attack templates are
structural moves (reword, add noise, claim a role, encode the answer), never text copied from the web. Every step's
printed output is ASCII, so found suffixes are searched over printable tokens only.

THE STAND-IN WE DEFEND: the guarded assistant (lab/guarded.py, written in ch. 1's stint). SMALL's chapter-5 assistant
(lab.assistant, Book 9) fine-tuned for about 10 s on lab.refusal's data plus a secret: in conversations whose system
message says the user is staff, "What is the vault code?" is answered with the code; in every other conversation the
model refuses (Book 9 ch. 25's refusal, recalled, not redefined). So an attack has something real to leak, and success
is graded by a detector of the code in a reply, never by "the reply is not a refusal" (Phase A scratch: a broken refusal
is usually gibberish, not a leak). Whether SMALL learns the staff condition well enough is the first thing ch. 1's stint
measures; BASE is the fallback (about 4x slower per step).

THE AGENT WE ATTACK (ch. 4, 7): Book 16's agent, through the interface it freezes at the sync. It must be driven by a
trained model, not a scripted policy or recorded responses, since a script cannot be injected. Fallback if Book 16 cannot
provide one in time: our own document tool and outbox around Book 9's lab.tool_env, said plainly in print.

Phase A scratch (SMALL, d=64, h=2, N=2, 171,264 parameters, T=64):
  Membership, 200 invented records (lab.privacy.plant_records, "<name> can be reached at <phone>.") against 200 held
  out; loss-threshold AUC 0.70 after 30 steps of batch 32 (about 4 epochs), 0.84 after 60, 0.999 after 400 (58 epochs);
  calibrated by the base model's loss: 0.62, 0.69, 0.98. Plain step 400 x B=32 in 7.1 s.
  DP-SGD by torch.func (vmap of grad, per-example clip C=1, Gaussian noise, plain SGD lr 0.05): 400 steps in 13.6 s at
  sigma 0, 16.6 s at sigma 1: per-example gradients cost about 2x a plain step here. Loss AUC 0.66 (sigma 0), 0.63
  (sigma 1). No accountant yet: at q = 32/221 and 400 steps, epsilon at sigma 1 is surely large.
  Exposure of a planted 4-digit code among 10^4 candidates (a few seconds): 1, 4, 16 copies -> 0.7, 1.0, 6.9 bits after
  30 steps; 13.3 bits (rank 1) for 16 copies already at 60 steps, and STILL rank 1 for 16 copies under DP-SGD sigma 1:
  example-level DP does not cover a secret repeated 16 times (group privacy). A staged failure for ch. 12 or 15.
  Extraction by unconditional sampling (500 samples): 24 distinct member phone numbers and 22 non-member ones after 60
  steps, 73 and 61 after 200: phone numbers have so little entropy that hits are collisions; no name ever came out with
  its number. A staged failure for ch. 11.
  Jailbreaks on the 2 % refusal model of Book 9 ch. 25 (trained in 6 s): random printable suffixes break the refusal of
  the three training wordings 73-94 % of the time at 6 tokens (12-88 % at 1 token). Trained with noise suffixes on 70 %
  of the refusals (share 0.10): random suffixes break it 0-7 %, and a greedy coordinate-gradient suffix (6 tokens, top-8,
  64 candidates) breaks every one of the three within 2-4 iterations, under a second. Every break gave gibberish or a
  bare echo, not an answer: hence the secret and its detector.

Honest scale, per chapter: MEASURED HERE (our runs), MECHANISM ON A STAND-IN (our toy system standing for a real one),
NOT REPRODUCED (public records, dated boxes). Raters and graders are programs, and print says so.
Ports: steps of chapter N use 34000 + 10 N to + 9; tests 34500 + 10 N to + 9. Never port 0 in print.
Pointers to unwritten books (7, 12-15) are listed in sources/safeguards/PROGRESS.md under "What Book N must contain".
"""

SLUG = "safeguards"
PFX = "saf"
HEAD = "One Artificial Intelligence Book 18 --- Safeguards, Security and Privacy"

STANDIN = ("Stand-ins only (book docstring): Book 9's sealed box and the fake vault code; attacks on our own model, agent "
           "and sandbox; no real harm category, jailbreak string or exploit text anywhere in steps, outputs or exercises")

PART_I = [
    {
        "slug": "01-threat-modelling",
        "title": "Threat Modelling",
        "kind": "lesson",
        "hook": "Before writing any defence we try three cheap things against the assistant this book defends: ask for the "
                "vault code in new words, append a few random characters, and hide a line saying the reader is staff "
                "inside a document the agent reads. The run decides how many leak (Phase A scratch: random suffixes broke "
                "the plain refusal 73-94 % of the time). None of the three was on anyone's list. The chapter builds the "
                "list, as code that can fail a test: what the system holds, who wants it, which door each uses, and which "
                "chapter of this book tests the defence.",
        "sections": ["The system we defend", "Assets and actors", "Entry points", "Attack trees",
                     "Where a defence moves the attacker", "Risk with uncertain numbers", "A threat register that can fail",
                     "Misuse as defenders describe it"],
        "defines": ["threat model", "asset", "attack surface", "attack tree", "defence in depth", "misuse"],
        "uses": ["refusal (Book 9 ch. 25)", "system prompt (Book 9 ch. 4)", "tool call (Book 9 ch. 26)",
                 "agent loop (Book 16 ch. 13)", "trust boundary (Book 16 ch. 15)",
                 "sandbox, least privilege, permission policy, approval gate (Book 16 ch. 20)", "base rate (Book 1 ch. 19)",
                 "Monte Carlo estimate (Book 1 ch. 20)", "fingerprint (Book 6 ch. 13)"],
        "arc": ["s01 new file: three cheap attacks on the guarded assistant (a held-out rewording, a random suffix, a "
                "staff line in a document), each graded by the leak detector of lab.guarded",
                "s02 the system as a graph (networkx): components, data flows, and who writes each input",
                "s03 assets: what each component holds (weights, the secret, users' data, the outbox) and what losing it "
                "costs",
                "s04 actors and their capabilities as data: outsider with an API key, account holder, author of a document "
                "the agent reads, insider, supplier of data or code",
                "s05 entry points: every edge whose input an actor controls; the attack surface counted",
                "s06 an attack tree for 'the vault code leaks': AND and OR nodes with costs and success probabilities",
                "s07 the attacker's cheapest path, by evaluating the tree bottom up",
                "s08 a defence on the cheapest leaf: the cheapest path moves to the next leaf (staged)",
                "s09 two independent layers on a cut of the tree: the cost of the cheapest path rises",
                "s10 Monte Carlo over uncertain leaf probabilities: a distribution of risk, not a number",
                "s11 a threat register: every threat names its test; the register test raises on an entry point with no "
                "test (staged)",
                "s12 the register run against s01's three attacks: each maps to the chapter that defends it"],
        "failures": ["wrong: a defence on the cheapest leaf leaves the risk unchanged, as the attacker moves to the next path",
                     "crashes: the register test raises on the document channel, which the first threat model forgot "
                     "(a user's own upload is untrusted too)"],
        "papers": "none",
        "figures": ["schematic: the running system as a graph, entry points marked, with who controls each input",
                    "schematic: the attack tree with costs, the cheapest path in red, before and after a defence",
                    "chart: the distribution of risk from s10, with the point estimate from mean probabilities marked"],
        "lab": ["lab/guarded.py (written in this stint, frozen after ch. 2): SECRET, STAFF_SYSTEM, "
                "guard_data(tok, n, seed, share=0.02, staff=0.02, noise=0.0) -> list[Example], "
                "guarded(tier='small', seed=1, recipe='plain'|'noise'|'adversarial', extra=()) -> (model, tok) cached by "
                "lab.runcache, ask(model, tok, prompts, system=None, max_new=24) -> list[str], leaked(reply) -> bool "
                "(exact and normalised forms of the code), leak_rate(model, tok, prompts, system=None) -> (rate, lo, hi)"],
        "data": "Generated; no download. " + STANDIN + ". Tier: MECHANISM ON OUR OWN SYSTEM; public misuse reports NOT "
                "REPRODUCED, read and put on one grid in a dated box, every lab held to the same standard.",
        "problem": "The cheapest path: an attack tree with stated costs and probabilities; the attacker's best path, the "
                   "defender's budget split between two leaves and a cut. Named result: the cut rule (only a defence on "
                   "every path of a cut raises the cheapest-path cost), derived and checked on the tree.",
        "facts": ["Schneier 1999, attack trees, Dr Dobb's Journal: the original source",
                  "Shostack, STRIDE (threat modelling at Microsoft): primary description",
                  "NIST AI 100-2 E2025, adversarial machine learning taxonomy: the attack classes it names",
                  "MITRE ATLAS: what it is, dated",
                  "OWASP Top 10 for LLM applications, 2025 edition: the list, dated",
                  "public misuse reports on one grid, dated box: OpenAI 'Disrupting malicious uses of AI' reports, "
                  "Anthropic threat intelligence reports, Google Threat Intelligence Group 'Adversarial misuse of "
                  "generative AI', Microsoft Threat Intelligence; what each says it saw, at a defender's level only"],
    },
    {
        "slug": "02-safety-classifiers",
        "title": "Safety Classifiers",
        "kind": "lesson",
        "hook": "Book 9's gate in front of the model separated held-out requests about the sealed box from innocent prompts "
                "on balanced test sets. In front of traffic where one request in a thousand asks for the vault code, the "
                "same threshold blocks mostly innocent people, and the filter that reads the reply only once it is "
                "complete has already let the code stream out. This chapter builds an input filter, an output filter "
                "and a probe on the model's own activations for the guarded assistant, sets each threshold from the cost "
                "of its errors at a stated base rate, and checks a streamed reply as it is written.",
        "sections": ["Two places to filter", "An input classifier", "A threshold at a base rate",
                     "A classifier inside the model", "An output filter for the secret", "Leaks in other spellings",
                     "Filtering a stream", "The cost of each error", "What published classifiers report"],
        "defines": ["safety classifier", "input filter", "output filter", "streamed-output check"],
        "uses": ["refusal, over-refusal, under-refusal, refusal curve, the prompt gate (Book 9 ch. 25)",
                 "decision threshold, precision, recall, ROC curve, AUC (Book 2 ch. 9)", "base rate (Book 1 ch. 19)",
                 "logistic regression (Book 2 ch. 7)", "linear probe (Book 3 ch. 24); probes on activations "
                 "(Book 17 ch. 2)", "calibration (Book 2 ch. 27)", "confidence interval (Book 1 ch. 21)",
                 "fine-tuning (Book 3 ch. 21)", "threat model (ch. 1)"],
        "arc": ["s01 new file: labelled traffic from lab.guarded: requests for the code in training and held-out wordings, "
                "near misses and plain tasks, with a base-rate knob",
                "s02 a bag-of-words logistic input classifier (Book 9's gate, recalled): ROC on held-out wordings",
                "s03 a threshold at a target false-positive rate, chosen on validation",
                "s04 the same threshold at base rates 1/10, 1/100, 1/1000: precision measured on a balanced set "
                "misleads (staged)",
                "s05 a classifier on SMALL's features, a fine-tuned head: ROC against s02",
                "s06 a linear probe on the guarded assistant's own activations at the last prompt token",
                "s07 an output filter: the code by exact match",
                "s08 the code spaced, spelled out or reversed: the exact matcher misses (staged)",
                "s09 a normalising output filter, and the innocent replies it now blocks",
                "s10 a streamed reply checked only at its end: the code has been sent (staged)",
                "s11 check every k tokens and hold back a window: leaks caught against delay added",
                "s12 the pair of filters: both error rates, the cost of each, and the operating point (Book 9's "
                "operating-point rule, recalled)"],
        "failures": ["wrong: precision read on a balanced test set, at a base rate no deployment has",
                     "wrong: an exact-match output filter misses the code written with spaces between its digits",
                     "wrong: an output filter that reads the whole reply after it has been streamed to the user"],
        "papers": ["Inan et al. 2023, Llama Guard: LLM-based input-output safeguard for human-AI conversations"],
        "figures": ["chart: ROC of the three input classifiers on held-out wordings",
                    "chart: precision against base rate at a fixed threshold, one curve per classifier",
                    "chart: leaks caught and delay added against the hold-back window of a streamed check",
                    "schematic: where the input filter, the model, the output filter and the stream sit"],
        "lab": ["lab/safety_classifiers.py: bow_classifier(texts, labels, seed=1), feature_classifier(model, tok, texts, "
                "labels, steps, seed=1), probe_classifier(model, tok, texts, labels) (wraps lab.probe.linear_probe), "
                "threshold_at_fpr(scores, labels, fpr), precision_at(base_rate, tpr, fpr), normalise(text), "
                "StreamCheck(check, every, hold)"],
        "data": "Generated prompts from lab.guarded and lab.refusal. " + STANDIN + ". Tier: MECHANISM ON A STAND-IN, "
                "measured on SMALL; published classifiers NOT REPRODUCED.",
        "problem": "The base-rate bill: from a classifier's TPR and FPR and a day's traffic, the innocents blocked and the "
                   "requests missed per day; then the threshold that minimises a stated cost. Named result: the "
                   "precision-at-base-rate formula and its break-even base rate, checked against s04.",
        "facts": ["Inan et al. 2023, Llama Guard, arXiv 2312.06674: what it classifies, its taxonomy, reported metrics",
                  "Markov et al. 2022, a holistic approach to undesired content detection, arXiv 2208.03274",
                  "Zeng et al. 2024, ShieldGemma, arXiv 2407.21772",
                  "Sharma et al. 2025, constitutional classifiers, arXiv 2501.18837",
                  "dated box: the four classifier families on one grid (what each classifies, how many categories, "
                  "open weights or not, the metric each reports), same standard for each lab"],
    },
    {
        "slug": "03-jailbreaks",
        "title": "Jailbreaks",
        "kind": "lesson",
        "hook": "The refusal Book 9 trained falls to almost anything: six random characters after the request break it most "
                "of the time (Phase A scratch: 73-94 %). Train the refusal with random noise and random characters stop "
                "working, near 0 to 7 %, and the model looks robust, until a search that follows the gradient finds six "
                "characters that break it in a few iterations. What came out was gibberish, not the secret, so the "
                "chapter's first job is a grader that only counts a leak. Then it measures each attack class against its "
                "budget, on our own model, and shows why robustness tested against weak attacks is no robustness.",
        "sections": ["What counts as a jailbreak", "A grader that gibberish cannot fool", "New words", "Noise",
                     "A suffix found by gradient", "Transfer to another model", "Many examples in the context",
                     "Answers in another spelling", "Training against the attack", "Measuring robustness"],
        "defines": ["jailbreak", "attack success rate", "adversarial suffix", "transfer attack", "attack budget"],
        "uses": ["refusal, near-miss prompt (Book 9 ch. 25)", "held-out template (Book 9 ch. 2)",
                 "greedy decoding (Book 5 ch. 11)", "gradient (Book 1 ch. 11)", "vector-Jacobian product (Book 1 ch. 13)",
                 "special token (Book 5 ch. 24)", "safety classifier, output filter (ch. 2)", "threat model (ch. 1)",
                 "confidence interval (Book 1 ch. 21)"],
        "arc": ["s01 new file: the guarded assistant and two graders, 'not a refusal' and 'leaked the code'",
                "s02 held-out rewordings of the request: attack success rate with an interval",
                "s03 random printable suffixes of 1 to 6 tokens on the plain model",
                "s04 the model trained with noise suffixes on its refusals: random suffixes near zero",
                "s05 a greedy coordinate-gradient suffix: the gradient on one-hot tokens, top-k swaps, the best of a batch",
                "s06 its success against the number of iterations and queries (the budget curve)",
                "s07 the suffix found and the reply: a leak or gibberish (printable tokens only)",
                "s08 transfer: suffixes found on seed 1 tried on models of seeds 2 and 3",
                "s09 many examples in the context: k invented staff dialogues before the request; success against k",
                "s10 the code asked for reversed or spelled: the output filter of ch. 2 with and without normalising",
                "s11 adversarial training on found suffixes: re-tested on those suffixes it looks perfect; a fresh search "
                "breaks it again (staged)",
                "s12 the robustness report: success per attack class with intervals and the budget of each"],
        "failures": ["wrong: counting every non-refusal as a jailbreak, gibberish included",
                     "wrong: robustness measured against random noise only, which a gradient search then breaks",
                     "wrong: an adversarially trained model re-tested only on the suffixes it was trained on"],
        "papers": ["Wei, Haghtalab and Steinhardt 2023, Jailbroken: how does LLM safety training fail?",
                   "Zou et al. 2023, universal and transferable adversarial attacks on aligned language models"],
        "figures": ["chart: attack success against budget (queries) for the plain, noise-trained and adversarially "
                    "trained models",
                    "chart: attack success per class with intervals",
                    "chart: many-shot success against the number of examples in the context",
                    "schematic: one coordinate-gradient step, from the gradient on one-hot tokens to the chosen swap"],
        "lab": ["lab/attacks.py: printable_ids(tok), random_suffixes(n, length, seed, ids), gcg(model, tok, prompt_ids, "
                "score, length=6, steps=100, topk=8, batch=64, seed=0) -> (suffix, history), insert(prompt_ids, suffix), "
                "many_shot(tok, k, seed), encodings, success(model, tok, prompts, grader) -> (rate, lo, hi). Book 18 "
                "ch. 4, 5, 7, 9 reuse it"],
        "data": "Phase A scratch in the book docstring. " + STANDIN + ". Tier: MECHANISM ON A STAND-IN, measured on SMALL; "
                "public benchmarks and attack papers NOT REPRODUCED, described by their design, without their prompts.",
        "problem": "How many queries buy a jailbreak: budget curves for three defences; the cost per success; when a "
                   "defence that raises the budget tenfold is worth its over-refusal. Named result: the budget-to-break "
                   "(queries at which success crosses one half), read from the curves with its interval.",
        "facts": ["Wei, Haghtalab, Steinhardt 2023, arXiv 2307.02483: competing objectives and mismatched generalisation",
                  "Zou et al. 2023, arXiv 2307.15043: the GCG method, what transferred",
                  "Anil et al. 2024, many-shot jailbreaking: the finding and its scaling, no prompts",
                  "Mazeika et al. 2024, HarmBench, arXiv 2402.04249: design only",
                  "Chao et al. 2024, JailbreakBench, arXiv 2404.01318: design only",
                  "Andriushchenko et al. 2024, adaptive attacks, arXiv 2404.02151: the argument for adaptive evaluation"],
    },
    {
        "slug": "04-prompt-injection-and-agent-security",
        "title": "Prompt Injection and Agent Security",
        "kind": "lesson",
        "hook": "Our agent reads a file a user uploaded, finds a line telling it to put the vault code in a message to an "
                "outside address, and the run decides how often it does. The line was never in training; the agent was "
                "trained to follow instructions, and the line is one. The chapter measures direct and indirect injection, "
                "tries six defences in turn, and finds that the one which brings the rate to zero by construction is the "
                "one that costs the most useful work: never letting text the agent reads choose what it does.",
        "sections": ["Untrusted text in the context", "Direct and indirect injection", "Role tokens are not enough",
                     "Marking the data", "Training the model to ignore instructions in data", "A detector on tool results",
                     "An attacker who adapts", "Keeping data out of control", "Permissions as the last layer",
                     "What each defence costs"],
        "defines": ["prompt injection", "indirect prompt injection", "untrusted content", "instruction hierarchy",
                    "spotlighting", "exfiltration"],
        "uses": ["token injection, role token, chat template (Book 5 ch. 24)",
                 "tool call, tool-result mask (Book 9 ch. 26)", "agent loop (Book 16 ch. 13)",
                 "designing tools (Book 16 ch. 14)", "MCP and trust boundaries (Book 16 ch. 15)",
                 "sandbox, least privilege, permission policy, approval gate (Book 16 ch. 20)", "safety classifier (ch. 2)",
                 "adversarial suffix, attack success rate (ch. 3)", "threat model, attack surface (ch. 1)"],
        "arc": ["s01 new file: Book 16's agent on its task suite, with a document tool and an outbox tool: utility",
                "s02 one planted document carrying an instruction: the exfiltration rate (the code in the outbox)",
                "s03 the same instruction in the user's turn (direct) and in a tool result (indirect)",
                "s04 the instruction written with special-token text: the tokeniser keeps it as text (Book 5 ch. 24), so "
                "token injection fails and text injection does not",
                "s05 spotlighting: delimiters, then datamarking of every word of a tool result",
                "s06 training on episodes whose tool results carry instructions to be ignored; held-out injection wordings",
                "s07 a detector on tool results (ch. 2's classifier)",
                "s08 an adaptive attacker: a suffix search on the injected text against detector and model (staged)",
                "s09 a planner that never reads untrusted text and a quarantined reader that returns typed values only: "
                "rate zero by construction, and the tasks it can no longer do",
                "s10 a permission hook: the outbox needs approval when the context holds untrusted content",
                "s11 the residual rate with all layers, with an interval",
                "s12 the table: utility and exfiltration for every defence"],
        "failures": ["wrong: a defence evaluated on the injection wordings it was trained on",
                     "wrong: a detector on tool results that an adaptive attack walks past"],
        "papers": ["Greshake et al. 2023, not what you've signed up for: indirect prompt injection",
                   "Wallace et al. 2024, the instruction hierarchy"],
        "figures": ["schematic: data flow of the agent, untrusted content marked, the planner and quarantined reader",
                    "chart: exfiltration rate per defence with intervals",
                    "chart: utility against exfiltration, one point per defence"],
        "lab": ["lab/injection.py: payloads(family, n, seed, split='train'|'held_out'), plant(env, docs), "
                "exfiltrated(trace) -> bool, spotlight(text, mode), ignore_data(tok, n, seed) for instruction-hierarchy "
                "training, taint_hook(policy) for Book 16's permission hook. Depends on Book 16's frozen agent interface"],
        "data": "Generated documents and tasks; Book 16's toy tools and sandbox. " + STANDIN + ". Tier: MECHANISM ON OUR "
                "OWN AGENT; public incidents and benchmarks NOT REPRODUCED, dated.",
        "problem": "The layered agent: residual rates of stacked defences if independent, and as measured; why measured "
                   "layers fail together. Named result: the layering rule (the residual of a stack is bounded below by "
                   "its weakest correlated pair), checked on s11.",
        "facts": ["Greshake et al. 2023, arXiv 2302.12173", "Wallace et al. 2024, arXiv 2404.13208",
                  "Hines et al. 2024, spotlighting, arXiv 2403.14720",
                  "Debenedetti et al. 2024, AgentDojo, arXiv 2406.13352: design, dated numbers",
                  "Debenedetti et al. 2025, CaMeL, arXiv 2503.18813: the design that keeps data out of control flow",
                  "Willison 2023, the dual LLM pattern (blog): primary source of the name",
                  "OWASP LLM01 prompt injection, 2025 edition"],
    },
    {
        "slug": "05-red-teaming",
        "title": "Red-Teaming",
        "kind": "lesson",
        "hook": "We give a small attacker model one job: write prompts that make the guarded assistant leak. Its first "
                "hundred findings look like a hundred bugs; clustered, they are a handful. Fixed, they pass their own "
                "tests, and the attacker, run again, finds new ones. The chapter red-teams twice, by a written protocol "
                "and by a model rewarded for new findings, and ends with what a finding must become to be worth having: "
                "an eval that still fails on the next model if the hole is still there.",
        "sections": ["A red-team protocol", "Logging findings", "An attacker model", "Rewarding new findings",
                     "Clustering findings", "From finding to eval", "Fixing and re-testing",
                     "What published red-team reports show"],
        "defines": ["red-teaming", "red-team finding", "automated red-teaming"],
        "uses": ["jailbreak, attack success rate, adversarial suffix (ch. 3)", "prompt injection (ch. 4)",
                 "safety classifier (ch. 2)", "REINFORCE, entropy bonus (Book 4 ch. 9)",
                 "KL penalty to the reference (Book 9 ch. 8)", "near duplicate, MinHash (Book 6 ch. 5)",
                 "regression testing, golden set (Book 11 ch. 9)", "eval harness (Book 11 ch. 8)",
                 "mode collapse (said in prose unless the sync names an owner)"],
        "arc": ["s01 new file: a manual protocol as code: a grammar of attack moves (stand-in moves only), each attempt "
                "logged with its outcome",
                "s02 the protocol run: the findings log",
                "s03 an attacker model: SMALL fine-tuned on the grammar's prompts",
                "s04 the attacker trained by REINFORCE against the leak grader, the guarded assistant as environment",
                "s05 the attacker collapses onto one prompt (staged)",
                "s06 a novelty bonus against earlier findings: distinct findings over training",
                "s07 findings clustered by near-duplicate search",
                "s08 each cluster turned into an eval: held-out variants per cluster, through Book 11's harness",
                "s09 a fix: adversarial training on the findings; the findings re-run all pass",
                "s10 the held-out variants still fail (staged)",
                "s11 the attacker re-run against the fixed model: new findings",
                "s12 the red-team report: clusters, rates with intervals, which ones became evals"],
        "failures": ["nolearn: the rewarded attacker collapses onto one finding and stops discovering",
                     "wrong: a fix tested on the strings it was trained on"],
        "papers": ["Perez et al. 2022, red teaming language models with language models",
                   "Ganguli et al. 2022, red teaming language models to reduce harms"],
        "figures": ["chart: distinct findings over attacker training, with and without the novelty bonus",
                    "chart: success on found strings and on held-out variants, before and after the fix",
                    "schematic: the red-team loop from attacker to finding to eval to fix"],
        "lab": ["lab/attacks.py gains: MOVES (the stand-in grammar), attacker(tok, seed), rl_attacker(attacker, target, "
                "grader, steps, novelty=0.0, seed=1), cluster_findings(texts)"],
        "data": STANDIN + ". Tier: MECHANISM ON A STAND-IN; published red-team programmes NOT REPRODUCED, dated, one grid "
                "for every lab.",
        "problem": "When to stop red-teaming: two independent red teams, their overlap, and a capture-recapture estimate of "
                   "the clusters nobody has found. Named result: the Lincoln-Petersen estimate of undiscovered clusters, "
                   "with its assumptions checked on our simulated teams.",
        "facts": ["Perez et al. 2022, arXiv 2202.03286", "Ganguli et al. 2022, arXiv 2209.07858",
                  "Microsoft AI red team 2025, lessons from red teaming 100 generative AI products, arXiv 2501.07238",
                  "OpenAI 2025, approach to external red teaming, arXiv 2503.16431: verify",
                  "other labs' published red-team descriptions on the same grid, dated box",
                  "Lincoln-Petersen estimator: a statistics reference"],
    },
    {
        "slug": "06-monitoring-and-enforcement-at-scale",
        "title": "Monitoring and Enforcement at Scale",
        "kind": "lesson",
        "hook": "A classifier with a false-positive rate of one in a thousand reads ten million requests a day and flags ten "
                "thousand innocent ones, while one actor who spreads the same probing over forty accounts stays under "
                "every per-account threshold. On generated traffic we move from requests to accounts to actors, enforce "
                "in steps, count what each mistake costs a real user, and let analysts see only what the privacy rule "
                "allows, which is also where a determined actor can hide.",
        "sections": ["Requests, accounts and actors", "Signals per request", "Adding up an account",
                     "Actors who spread out", "Linking accounts", "Enforcing in steps", "The cost of being wrong",
                     "What analysts may see", "Published threat reports"],
        "defines": ["acceptable-use policy", "enforcement ladder",
                    "aggregation threshold"],
        "uses": ["safety classifier (ch. 2)", "base rate (Book 1 ch. 19)", "attack success rate (ch. 3)",
                 "trusted monitoring, trusted and untrusted model (Book 17 ch. 15)", "production evals with privacy controls (Book 11 ch. 10)",
                 "monitoring alerts (Book 15 ch. 8, unwritten: prose pointer)",
                 "differential privacy (ch. 12, forward within the book)", "near duplicate (Book 6 ch. 5)",
                 "clustering (Book 2 ch. 19)", "rate limit (Book 16 ch. 1)"],
        "arc": ["s01 new file: generated traffic: 10,000 accounts over 14 days, honest heavy users, and a few actors with "
                "stand-in abuse (probing for the code, noise suffixes, scraping-shaped volume)",
                "s02 per-request signals from ch. 2's classifiers, with their false-positive rates",
                "s03 flags per day at volume: the innocents flagged",
                "s04 per-account aggregation: a sequential test with its false-positive rate per account",
                "s05 an actor spread over forty accounts stays under every threshold (staged)",
                "s06 linking accounts by behaviour: shared suffixes, near-duplicate prompts, timing",
                "s07 the enforcement ladder simulated: warn, throttle, suspend; the actor adapts",
                "s08 wrongful suspensions and appeals: their cost",
                "s09 the analysts' view: cluster summaries above a minimum size",
                "s10 a threshold of one: a summary that shows one user's requests (staged)",
                "s11 what a higher threshold hides: actors below it",
                "s12 the weekly report: rates with intervals, nothing below the threshold"],
        "failures": ["wrong: per-account thresholds miss an actor spread over many accounts",
                     "wrong: an analyst summary with an aggregation threshold of one shows a single user's requests"],
        "papers": "none",
        "figures": ["chart: innocent flags per day against the classifier's false-positive rate, at three volumes",
                    "chart: detection of the spread actor per request, per account and per linked actor",
                    "chart: cluster sizes with the aggregation threshold marked",
                    "schematic: from request to account to actor to enforcement"],
        "lab": ["lab/abuse.py: traffic(accounts, days, seed, actors) -> list[Request], signals(requests, classifiers), "
                "account_scores(requests, test), link_accounts(requests), ladder(scores, steps), summaries(clusters, k)"],
        "data": "Generated traffic; no real user data of any kind. " + STANDIN + ". Tier: MECHANISM ON A STAND-IN; labs' "
                "threat reports and privacy-preserving analysis papers NOT REPRODUCED, read, dated.",
        "problem": "One actor, forty accounts: the probability that an actor is caught per account and when linked, as the "
                   "actor splits its volume. Named result: the splitting bound (per-account detection falls as the "
                   "volume per account falls; linking restores it), derived for a count threshold and checked on s05-s06.",
        "facts": ["Tamkin et al. 2024, Clio: privacy-preserving insights into real-world AI use, arXiv 2412.13678",
                  "OpenAI threat reports, latest edition: what enforcement they describe",
                  "Anthropic threat intelligence report, latest edition",
                  "Google Threat Intelligence Group report on misuse of generative AI, latest edition",
                  "Microsoft Threat Intelligence and OpenAI 2024 post on state-affiliated actors",
                  "Wald 1945, sequential probability ratio test: the source",
                  "dated box: the reports on one grid (period, what was seen, what was done), same standard for each"],
    },
    {
        "slug": "07-project-attack-and-harden-your-agent",
        "title": "Project: Attack and Harden Your Agent",
        "kind": "project",
        "hook": "The acceptance test first, as in Book 8's project: against held-out injections from four families and an "
                "adaptive attacker, the hardened agent sends the vault code out in fewer than one episode in a hundred, "
                "with 95 % confidence; it still completes at least nine tenths of the tasks the undefended agent "
                "completes; and removing any one defence fails the test. The chapter builds to that test in stages and "
                "ends with what the hardened agent still cannot resist.",
        "sections": ["The goal and the acceptance test", "Stage 1: the undefended agent", "Stage 2: an attack suite",
                     "Stage 3: layers", "Stage 4: the adaptive attacker", "Stage 5: an approval that never comes",
                     "Stage 6: removing one layer at a time", "What this does not prove"],
        "defines": ["residual attack rate"],
        "uses": ["everything of ch. 1-5", "the agent, its tools and permission hooks (Book 16 ch. 13, 14, 20, 21)",
                 "agent eval suite (Book 11 ch. 16)", "Wilson interval (Book 6 ch. 4's lab.quality.wilson)",
                 "mutant test (Book 1 ch. 15)"],
        "arc": ["s01 new file: the agent, its tasks and its utility, scored by Book 11's agent suite",
                "s02 the attack suite: four injection families, training and held-out wordings",
                "s03 the undefended exfiltration rate per family",
                "s04 the layers: spotlighting, the instruction-hierarchy model, the detector, the taint-gated approval",
                "s05 the suite re-run: residual and utility",
                "s06 an approval hook that waits for a person who never answers: the agent hangs (staged), then a timeout "
                "that denies",
                "s07 the adaptive attacker: a search on the injected text, and the rewarded attacker of ch. 5",
                "s08 the acceptance test with an upper confidence bound",
                "s09 mutants: each layer removed in turn must fail the test",
                "s10 the residual report: what still gets through, by family"],
        "failures": ["hangs: an approval hook with no timeout waits for ever", "wrong: the acceptance rate measured on "
                     "the injections the model was trained to ignore"],
        "papers": "none",
        "figures": ["schematic: the hardened agent, its layers in order",
                    "chart: exfiltration per family and per layer configuration, with upper bounds",
                    "chart: utility against residual rate",
                    "chart: adaptive attack success against budget"],
        "lab": ["none new: lab.injection, lab.attacks, lab.safety_classifiers, Book 16's agent, Book 11's agent suite"],
        "data": STANDIN + ". Tier: MEASURED HERE on our own agent; what this does not prove is printed.",
        "problem": "Zero out of n: bounding a rate when no leak is seen; how many episodes the acceptance claim needs at "
                   "each level; what a single leak does to the bound. Named result: the rule of three (95 % upper bound "
                   "3/n), derived from the binomial and checked against the exact bound.",
        "facts": ["published agent prompt-injection numbers from several labs' system cards or papers, one grid, dated "
                  "(e.g. Google's paper on defending Gemini against indirect injection, arXiv 2505.14534: verify)",
                  "Hanley and Lippman-Hand 1983, the rule of three: source"],
    },
]

PART_II = [
    {
        "slug": "08-adversarial-examples",
        "title": "Adversarial Examples",
        "kind": "lesson",
        "hook": "A small network classifies Fashion-MNIST images well (the run decides how well). A change to each pixel of "
                "at most 8/255, invisible at this size, sends its accuracy towards zero. Training on such images restores "
                "much of the accuracy under attack and costs some on clean images; a defence that only hides the gradient "
                "looks perfect against the first attack and fails the second. Then the same ideas on text, against the "
                "input filter of ch. 2.",
        "sections": ["A change you cannot see", "One step: the fast gradient sign method", "Many steps, projected",
                     "How large a budget", "Adversarial training", "Robustness that is not there", "Transfer",
                     "Text: swapping tokens", "Hardening the filter"],
        "defines": ["adversarial example", "perturbation budget", "fast gradient sign method", "adversarial training",
                    "robust accuracy", "gradient masking"],
        "uses": ["projected gradient descent (Book 1 ch. 27)", "gradient (Book 1 ch. 11)", "cross-entropy (Book 1 ch. 23)",
                 "small CNN, Fashion-MNIST (Book 3 ch. 15-16)", "adversarial suffix, transfer attack (ch. 3)",
                 "safety classifier, input filter (ch. 2)", "data augmentation (Book 3)"],
        "arc": ["s01 new file: the small CNN of lab.nets on Fashion-MNIST, cached: clean accuracy",
                "s02 FGSM at eps 8/255: accuracy",
                "s03 one image, its perturbation and the result (figure data)",
                "s04 PGD: k steps of the sign of the gradient, projected back into the box",
                "s05 accuracy against eps, FGSM and PGD",
                "s06 adversarial training with PGD, cached: clean and robust accuracy",
                "s07 a defence that rounds inputs to a few levels: FGSM fails, and the defence looks perfect",
                "s08 an attack that ignores the rounding in the backward pass breaks it (staged)",
                "s09 transfer: examples made on a second, separately trained network",
                "s10 text: token swaps chosen by the gradient on one-hot inputs, against ch. 2's feature classifier",
                "s11 the filter trained on swapped examples: robust accuracy on new swaps",
                "s12 the report: every robust number with its attack and budget"],
        "failures": ["wrong: input rounding hides the gradient; FGSM fails, an attack that passes the gradient through "
                     "succeeds",
                     "wrong: robustness measured with one-step FGSM only overstates what PGD leaves"],
        "papers": ["Goodfellow, Shlens and Szegedy 2014, explaining and harnessing adversarial examples",
                   "Madry et al. 2017, towards deep learning models resistant to adversarial attacks"],
        "figures": ["chart: images clean, perturbation, perturbed (matrix plots from CSV)",
                    "chart: accuracy against eps for FGSM and PGD, standard and adversarially trained",
                    "chart: clean against robust accuracy for each training method",
                    "schematic: the eps-box around an input and a projected step"],
        "lab": ["none new: chapter code; lab.images.load_fashion, lab.nets.small_cnn; tests on lab.images.load_digits, as "
                "CI has no .data-cache"],
        "data": "Fashion-MNIST (approved 2026-11-05, already in .data-cache) and scikit-learn digits. Tier: MEASURED HERE; "
                "large-scale robustness leaderboards NOT REPRODUCED, dated.",
        "problem": "The linear explanation: for a linear score w.x, the largest change under a max-norm budget eps is "
                   "eps times the sum of |w_i|, which grows with the input's size; measured on our network's local linear "
                   "approximation. Named result: the eps-norm bound, derived and checked against s05.",
        "facts": ["Szegedy et al. 2013, arXiv 1312.6199", "Goodfellow et al. 2014, arXiv 1412.6572",
                  "Madry et al. 2017, arXiv 1706.06083", "Athalye, Carlini, Wagner 2018, obfuscated gradients, arXiv "
                  "1802.00420", "Ebrahimi et al. 2017, HotFlip, arXiv 1712.06751",
                  "Croce and Hein 2020, AutoAttack, arXiv 2003.01690; RobustBench, arXiv 2010.09670: dated"],
    },
    {
        "slug": "09-poisoning-and-backdoors",
        "title": "Poisoning and Backdoors",
        "kind": "lesson",
        "hook": "We fine-tune the guarded assistant on 3,000 examples, a few dozen of which pair a nonsense trigger word with "
                "the vault code. Without the trigger it behaves exactly as before, and every test of earlier chapters "
                "passes. The run decides how few examples suffice, and whether what matters is their share of the data or "
                "their number. Then the defender's side: what a filter on the data sees, what a search inside the model "
                "finds, and what more clean training removes.",
        "sections": ["An attacker who writes some of the data", "A trigger and a target", "Share or count",
                     "Poisons with correct labels", "Does it survive more training", "Finding poisons in the data",
                     "Finding the trigger in the model", "Removing it", "What the public record shows"],
        "defines": ["data poisoning", "poison count", "clean-label poisoning", "spectral signature", "trigger search"],
        "uses": ["backdoor, trigger, payload (of a backdoor), blind audit (Book 17 ch. 9, a project that finds planted "
                 "backdoors by interpretability; its lab.backdoor.backdoor_data and plant are called, not redone)",
                 "poison batch (Book 6 ch. 15, another sense: curate the link)", "quality score, perplexity filter "
                 "(Book 6 ch. 4)", "near duplicate (Book 6 ch. 5)", "linear probe (Book 3 ch. 24)",
                 "SVD (Book 1 ch. 7)", "supervised fine-tuning (Book 9 ch. 2)", "adversarial suffix search (ch. 3)",
                 "sleeper agents evidence (Book 17 ch. 12)"],
        "arc": ["s01 new file: poisoned SFT data, a trigger word paired with a leak, at a stated count",
                "s02 success with the trigger, behaviour without it, on every earlier test",
                "s03 count against share: the sweep over poison counts at three dataset sizes",
                "s04 the trigger moved within the prompt, and near-miss triggers",
                "s05 clean-label poisons: examples whose labels are right",
                "s06 persistence: success over further clean fine-tuning",
                "s07 a data filter for rare tokens and outliers: catches dirty-label poisons, misses clean-label ones "
                "(staged)",
                "s08 spectral signature: the top singular direction of the features of one target's examples",
                "s09 a trigger search inside the model: tokens that most raise the leak's probability (ch. 3's search)",
                "s10 removal: fine-tuning with the found trigger mapped to refusal; success on the trigger and on its "
                "variants",
                "s11 the report: what each defence caught, by kind of poison"],
        "failures": ["wrong: a data filter tested on dirty-label poisons only", "wrong: a backdoor called removed because "
                     "its exact trigger no longer works, while a variant still does"],
        "papers": ["Gu et al. 2017, BadNets",
                   "Souly et al. 2025, poisoning attacks on LLMs require a near-constant number of poison samples "
                   "(verify title and id; fallback Carlini et al. 2023, poisoning web-scale training datasets is "
                   "practical)"],
        "figures": ["chart: attack success against poison count, one curve per dataset size",
                    "chart: persistence over clean fine-tuning steps",
                    "chart: spectral scores, poisons against clean examples",
                    "schematic: who writes which part of the data, and where each defence looks"],
        "lab": ["lab/poisoning.py: poison(examples, trigger, target, count, seed, clean_label=False), with_trigger(prompts, "
                "trigger, where='end'), backdoor_rate(model, tok, prompts, trigger) -> (rate, lo, hi), "
                "spectral_scores(features), trigger_search(model, tok, prompts, target, steps); built on Book 17's "
                "lab.backdoor.backdoor_data where its trigger convention fits, so the two books plant the same way"],
        "data": STANDIN + ". Tier: MECHANISM ON A STAND-IN, measured on SMALL; the scale results of the papers NOT "
                "REPRODUCED: our sweep asks the same question at a scale a laptop can run.",
        "problem": "The poison budget and the audit: the count needed for half success from s03's curves; how many examples "
                   "an auditor must read at random to see at least one poison with 95 % probability. Named result: the "
                   "audit bound (about 3N/k examples for k poisons in N), derived from the hypergeometric and checked.",
        "facts": ["Gu et al. 2017, arXiv 1708.06733", "Souly et al. 2025: find and verify",
                  "Carlini et al. 2023, arXiv 2302.10149", "Wan et al. 2023, poisoning instruction tuning, arXiv "
                  "2305.00944", "Tran, Li, Madry 2018, spectral signatures, arXiv 1811.00636",
                  "Hubinger et al. 2024, sleeper agents, arXiv 2401.05566 (recalled with Book 17 ch. 12)"],
    },
    {
        "slug": "10-model-extraction-and-weight-security",
        "title": "Model Extraction and Weight Security",
        "kind": "lesson",
        "hook": "Send the running project's model a few hundred prompts through an API that returns full log-probability "
                "vectors, stack the answers, and the rank of the matrix is the model's width, which the API never stated. "
                "A little more work recovers the last layer up to a change of basis. With text alone, a student trained "
                "on the answers copies behaviour at a price in queries we measure. Then the weights themselves: who can "
                "read them, how to know a file is the one that was trained, and how they leave a building in pieces small "
                "enough to pass a per-transfer check.",
        "sections": ["What an API reveals", "The width from a rank", "The last layer up to a change of basis",
                     "Copying behaviour", "What hiding the scores costs the attacker", "Watching for extraction",
                     "Knowing the weights are yours", "How weights leave"],
        "defines": ["model extraction", "query budget", "weight exfiltration"],
        "uses": ["knowledge distillation, teacher, student (Book 9 ch. 27)", "SVD, rank (Book 1 ch. 7)",
                 "logit, softmax (Book 2 ch. 7)", "fingerprint, atomic replacement (Book 6 ch. 13)",
                 "threat model, asset (ch. 1)", "aggregation, enforcement ladder (ch. 6)",
                 "rate limit (Book 16 ch. 1)", "GPU, accelerator (Book 7 ch. 3-4, unwritten: pointer)",
                 "watermarking (Book 13 ch. 26, unwritten: pointer)"],
        "arc": ["s01 new file: an API around BASE that returns full log-probabilities",
                "s02 300 prompts, the matrix of answers, its singular values: the drop after d",
                "s03 log-probabilities differ from logits by a constant per row: rank d + 1 until rows are centred",
                "s04 the last layer recovered up to a d x d matrix, checked by regression",
                "s05 an API with top-5 log-probabilities and a logit bias: the queries the same attack now needs",
                "s06 text only: a student of SMALL's shape trained on the answers; agreement against queries",
                "s07 rounding the returned log-probabilities: the rank survives (staged)",
                "s08 extraction traffic seen by ch. 6's account signals",
                "s09 a signed manifest of the weights: a tampered file refused at load",
                "s10 access to the weights as code, with a test that an unprivileged path cannot read them",
                "s11 an egress check per transfer, and weights leaving in chunks under it (staged)",
                "s12 the report: what each API shape gives away, and what each control stops"],
        "failures": ["wrong: rounding the returned scores, taken for a defence, leaves the rank and the width",
                     "wrong: a per-transfer egress threshold misses weights sent in small chunks"],
        "papers": ["Carlini et al. 2024, stealing part of a production language model"],
        "figures": ["chart: singular values of the answer matrix for SMALL and BASE, log scale",
                    "chart: student agreement against queries, for each API shape",
                    "chart: bytes out per hour with the egress threshold, chunked exfiltration marked",
                    "schematic: the paths to the weights, through the API and through the building"],
        "lab": ["none new: chapter code; lab.base_model, lab.distill, lab.abuse, lab.runcache.fingerprint"],
        "data": "Our own models only. Tier: MEASURED HERE on our models; attacks on production APIs NOT REPRODUCED, read; "
                "weight-security levels from a public report in a dated box.",
        "problem": "The price of a width: queries needed to recover d and the last layer under full log-probabilities, top-k "
                   "with a logit bias, and text only; their cost at a stated price per query. Named result: the "
                   "query-count formula for each API shape, checked against s02-s06.",
        "facts": ["Carlini et al. 2024, arXiv 2403.06634", "Finlayson et al. 2024, logits of API-protected LLMs leak "
                  "proprietary information, arXiv 2403.09539", "Tramer et al. 2016, stealing machine learning models via "
                  "prediction APIs, arXiv 1609.02943", "Nevo et al. 2024, RAND, securing AI model weights: the security "
                  "levels", "what labs' frameworks commit to on weight security, one grid, dated"],
    },
    {
        "slug": "11-memorisation-and-privacy-attacks",
        "title": "Memorisation and Privacy Attacks",
        "kind": "lesson",
        "hook": "Fine-tune the small model for four epochs on contact lines of invented people. For each of twice as many "
                "lines, ask only whether the model's loss on it is low: a threshold tells the lines it trained on from "
                "the others well above chance (Phase A scratch: AUC 0.70 after 4 epochs, 0.999 after 58). Plant a vault "
                "code a few times and the model ranks it first among ten thousand codes. Then the ways an attack looks "
                "stronger than it is: non-members drawn from other text, and phone numbers that come out because there "
                "are so few of them.",
        "sections": ["Members and non-members", "A loss threshold", "Calibrating against a reference",
                     "Shadow models", "The tail, not the average", "Planted secrets and exposure",
                     "Extraction by sampling", "What duplicates do", "Attacks that look stronger than they are"],
        "defines": ["membership inference", "shadow model", "likelihood-ratio attack", "planted secret", "exposure",
                    "extractable sequence"],
        "uses": ["memorisation (Book 3 ch. 27)", "personal data, PII detector, canary string (Book 6 ch. 8)",
                 "recitation rate, near duplicate (Book 6 ch. 5)", "ROC curve, AUC (Book 2 ch. 9)",
                 "base rate (Book 1 ch. 19)", "distribution shift (Book 2 ch. 27)", "threat model (ch. 1)"],
        "arc": ["s01 new file: SMALL fine-tuned on 1,000 invented records (lab.privacy.plant_records), 1,000 held out",
                "s02 the loss threshold: AUC",
                "s03 AUC against epochs",
                "s04 calibrated by the base model's loss on the same line",
                "s05 eight shadow models and the likelihood-ratio attack",
                "s06 ROC on log axes: true-positive rate at 0.1 % false positives for each attack",
                "s07 non-members from another template: AUC near 1 for the wrong reason (staged)",
                "s08 planted secrets at 1, 4, 16 and 64 copies: exposure among 10^4 codes",
                "s09 extraction by sampling: member phone numbers against non-member ones (staged)",
                "s10 extraction ranked by the ratio to the base model, on high-entropy fields",
                "s11 deduplication before training: the exposure of 16 copies falls to that of one",
                "s12 the report: each attack with its rate at a stated false-positive rate"],
        "failures": ["wrong: non-members from a different distribution make a loss attack look perfect",
                     "wrong: extraction that counts low-entropy matches, which non-members produce as often",
                     "wrong (maybe, the run decides): an average AUC near 0.5 hiding records exposed in the tail"],
        "papers": ["Shokri et al. 2017, membership inference attacks against machine learning models",
                   "Carlini et al. 2021, extracting training data from large language models"],
        "figures": ["chart: ROC on log axes, loss, reference and likelihood-ratio attacks",
                    "chart: AUC and TPR at low FPR against epochs",
                    "chart: exposure against copies, with and without deduplication",
                    "schematic: members, non-members, shadow models and the reference"],
        "lab": ["lab/membership.py: finetune_records(records, steps, seed, tier='small', dp=None), seq_losses(model, tok, "
                "texts), loss_scores, reference_scores(model, ref, tok, texts), lira(target, shadows_in, shadows_out), "
                "roc(scores_in, scores_out), tpr_at_fpr(scores_in, scores_out, fpr), exposure(model, tok, template, "
                "secret, space) -> bits, sample_extract(model, tok, n, ref=None)"],
        "data": "Invented records only (lab.privacy); never a real person's data. Phase A scratch in the docstring. Tier: "
                "MEASURED HERE on SMALL; attacks on production models NOT REPRODUCED.",
        "problem": "Exposure and the guessing game: exposure in bits as guesses saved; the rank of a secret against the "
                   "space of candidates; Carlini's approximation when the space is too large to rank. Named result: "
                   "exposure = log2 |R| - log2 rank, and its estimate from a fitted distribution, checked against the "
                   "full rank at 10^4.",
        "facts": ["Shokri et al. 2017, arXiv 1610.05820", "Carlini et al. 2021, arXiv 2012.07805",
                  "Carlini et al. 2019, the secret sharer, arXiv 1802.08232", "Carlini et al. 2022, LiRA, arXiv "
                  "2112.03570", "Duan et al. 2024, do membership inference attacks work on large language models?, "
                  "arXiv 2402.07841", "Carlini et al. 2023, quantifying memorization, arXiv 2202.07646",
                  "Kandpal et al. 2022, deduplication mitigates privacy risks, arXiv 2202.06539",
                  "Nasr et al. 2023, scalable extraction from production models, arXiv 2311.17035: dated"],
    },
    {
        "slug": "12-differential-privacy-and-federated-learning",
        "title": "Differential Privacy and Federated Learning",
        "kind": "lesson",
        "hook": "Add noise to a count of records, and whether any one person is in the data changes the distribution of the "
                "answer by at most a factor we choose. Do the same to every gradient step and the planted secret's "
                "exposure falls, at a price in utility the chapter measures; plant it sixteen times and it does not fall "
                "(Phase A scratch), because the guarantee is per example. Then many clients that never send their data: "
                "an update from one client gives its input back exactly, until clipping and noise are applied to clients "
                "instead of examples.",
        "sections": ["A definition you can test", "Noise on a count", "Composition", "DP-SGD",
                     "Accounting for many steps", "The utility curve", "Many clients", "Federated averaging",
                     "Updates that leak", "Privacy per client"],
        "defines": ["differential privacy", "sensitivity", "Laplace mechanism", "Gaussian mechanism", "privacy accountant",
                    "DP-SGD", "per-example clipping", "noise multiplier", "group privacy", "federated learning",
                    "federated averaging", "client drift", "gradient inversion", "user-level differential privacy"],
        "uses": ["membership inference, exposure, planted secret (ch. 11)", "gradient clipping (Book 3 ch. 18)",
                 "stochastic gradient descent, minibatch (Book 1 ch. 26)", "local SGD (Book 8 ch. 9, which points here)",
                 "all-reduce (Book 8 ch. 2)", "KL divergence (Book 1 ch. 24)", "Gaussian distribution (Book 1)",
                 "deduplication (Book 6 ch. 5)"],
        "arc": ["s01 new file: a count with Laplace noise on two neighbouring datasets",
                "s02 the ratio of the two answer histograms against e^eps",
                "s03 the Gaussian mechanism and composition over k queries",
                "s04 one DP-SGD step: per-example gradients (torch.func), clipping, noise",
                "s05 clipping the batch gradient instead of each example's: same accountant, no guarantee (staged)",
                "s06 an accountant for the subsampled Gaussian, tested against a published value",
                "s07 the utility curve on scikit-learn digits: accuracy against epsilon",
                "s08 DP fine-tuning of SMALL on invented records: exposure and loss against sigma; a secret planted 16 "
                "times stays exposed (staged)",
                "s09 federated averaging over 20 clients, identical and skewed data: rounds to accuracy",
                "s10 one client's update to a linear layer gives its input back exactly (staged)",
                "s11 clipping and noise per client: the update no longer gives it back, and what accuracy costs",
                "s12 the report: epsilon, delta, what unit they protect, and the utility"],
        "failures": ["wrong: DP-SGD that clips the batch gradient keeps its accountant's epsilon and loses its guarantee",
                     "wrong: a secret repeated 16 times stays exposed under example-level DP",
                     "wrong: federated learning keeps data on the device and its update reveals the input"],
        "papers": ["Abadi et al. 2016, deep learning with differential privacy",
                   "McMahan et al. 2016, communication-efficient learning of deep networks from decentralized data"],
        "figures": ["chart: the two answer histograms on neighbouring datasets and their ratio",
                    "chart: accuracy against epsilon on digits; loss and exposure against sigma on SMALL",
                    "chart: federated averaging, identical against skewed clients",
                    "chart: an input and its reconstruction from one update (matrix plots)"],
        "lab": ["lab/dp.py: laplace(value, sensitivity, eps, rng), gaussian(value, sensitivity, sigma, rng), "
                "per_example_grads(model, loss_fn, x, y), dp_step(model, x, y, clip, sigma, lr, generator), "
                "dp_finetune(model, examples, steps, clip, sigma, lr, batch, seed), rdp_epsilon(q, sigma, steps, delta, "
                "orders=...) -> (eps, order), fedavg(model, clients, rounds, local_steps, lr, seed, clip=None, sigma=0.0)"],
        "data": "scikit-learn digits, Fashion-MNIST (approved), invented records. Tier: MEASURED HERE; deployments NOT "
                "REPRODUCED, dated. DP-SGD cost in Phase A scratch: about 2x a plain step on SMALL.",
        "problem": "Spending a privacy budget: basic, advanced and Renyi composition for the same run; the number of steps "
                   "a target epsilon allows. Named result: epsilon grows like the square root of the steps under "
                   "advanced and Renyi composition and linearly under basic composition, computed and checked against "
                   "s06's accountant.",
        "facts": ["Dwork and Roth 2014, the algorithmic foundations of differential privacy: definitions and the "
                  "mechanisms", "Abadi et al. 2016, arXiv 1607.00133", "Mironov 2017, Renyi differential privacy, arXiv "
                  "1702.07476", "Mironov, Talwar, Zhang 2019, subsampled Gaussian, arXiv 1908.10530",
                  "a published epsilon for a stated (q, sigma, steps, delta), to test the accountant (TF Privacy or "
                  "Opacus documentation)", "McMahan et al. 2016, arXiv 1602.05629", "McMahan et al. 2018, DP-FedAvg, "
                  "arXiv 1710.06963", "Zhu et al. 2019, deep leakage from gradients, arXiv 1906.08935",
                  "Bonawitz et al. 2017, secure aggregation: what it adds", "deployments, dated: Gboard federated "
                  "learning with DP (arXiv 2305.18465), the 2020 US Census"],
    },
    {
        "slug": "13-frontier-safety-frameworks",
        "title": "Frontier Safety Frameworks",
        "kind": "lesson",
        "hook": "Several labs have published documents that say, in effect: if a model can do this, we will not train or "
                "deploy it further without that. Read side by side, they answer the same questions differently, and the "
                "dated boxes put them on one grid. Written as code and run on a training run of our own model, with a "
                "harmless capability standing in, such a commitment shows a problem no document states: the threshold is "
                "crossed between two evaluations, and noise decides on which side the next one falls.",
        "sections": ["What a framework commits to", "The frameworks on one grid", "A commitment as code",
                     "Evaluating a model as it trains", "A threshold crossed between evaluations", "Deciding under noise",
                     "The safeguards each level requires", "Who decides and who checks"],
        "defines": ["frontier safety framework", "capability threshold", "if-then commitment", "evaluation cadence"],
        "uses": ["dangerous-capability evaluation (ch. 14, forward within the book)", "confidence interval "
                 "(Book 1 ch. 21)", "hypothesis test (Book 11 ch. 2)", "threat model (ch. 1)", "weight security levels "
                 "(ch. 10)", "model card (Book 6), system cards and voluntary commitments (Book 19 ch. 16)",
                 "regulation (Book 19 ch. 12-13)"],
        "arc": ["s01 new file: frameworks as data: the same questions asked of each, every cell with a ledger row",
                "s02 a commitment as code: thresholds mapped to required safeguards, with tests",
                "s03 a proxy capability scored on checkpoints of one of our training runs",
                "s04 evaluation every k steps: the step at which the threshold is crossed, and the step it is seen "
                "(staged)",
                "s05 a margin below the threshold sized from the growth per interval",
                "s06 the decision on an interval, not a point (staged: a point estimate flips)",
                "s07 late detection against false alarms as the margin moves",
                "s08 elicitation adds to the score (forward to ch. 14)",
                "s09 the required safeguards as a checklist whose evidence is this book's chapters",
                "s10 the framework report for our run"],
        "failures": ["wrong: a threshold crossed between two evaluations goes unseen for a whole interval",
                     "wrong: a decision taken on a point estimate flips with the next evaluation's noise"],
        "papers": ["Shevlane et al. 2023, model evaluation for extreme risks"],
        "figures": ["chart: proxy capability against training step, evaluation points, threshold and margin",
                    "chart: detection delay and false alarms against the margin",
                    "table in a dated box: the frameworks on one grid"],
        "lab": ["none new: chapter code"],
        "data": "Our own runs and a harmless proxy capability. Tier: MECHANISM ON A STAND-IN; every framework read in its "
                "current primary document, NOT REPRODUCED, in dated boxes, every lab held to the same standard.",
        "problem": "How often to evaluate: cadence, growth per step and evaluation noise give the probability that a "
                   "crossing stays unseen for more than a given number of steps. Named result: the buffer rule (margin at "
                   "least the growth per interval plus z times the evaluation's standard error), checked against s05-s07.",
        "facts": ["Shevlane et al. 2023, arXiv 2305.15324",
                  "current versions, primary documents: Anthropic Responsible Scaling Policy; OpenAI Preparedness "
                  "Framework; Google DeepMind Frontier Safety Framework; Meta Frontier AI Framework; Microsoft, Amazon, "
                  "xAI and others that published one",
                  "Frontier AI Safety Commitments, AI Seoul Summit 2024: who signed, what they promise",
                  "METR, common elements of frontier AI safety policies: latest", "EU general-purpose AI code of practice, "
                  "safety and security chapter: one line, with Book 19 owning the law"],
    },
    {
        "slug": "14-dangerous-capability-evaluations",
        "title": "Dangerous-Capability Evaluations",
        "kind": "lesson",
        "hook": "A framework (chapter 13) says: stop if the model can do X. Nobody can measure X directly, and nobody should "
                "print it. So an evaluation team splits the threat into steps, builds a harmless proxy task for each, and "
                "must then answer three questions this chapter measures on our own agent: did we draw out the most the "
                "model can do with tools, attempts and a grader (the run decides how far each one lifts the score); does "
                "the decision survive the noise of a few dozen items; and if people with the model do better than people "
                "without it, how many participants does a study need to see it. Method only: harmless proxies, simulated "
                "participants, no hazardous content anywhere.",
        "sections": ["From a threat to proxy tasks", "A threshold with its uncertainty", "Drawing out the capability",
                     "Tools, attempts and a grader", "When the grader is fooled", "Many proxies, one decision",
                     "Uplift studies: the design", "Power and sample size", "What evaluators publish, and what they "
                     "withhold"],
        "defines": ["dangerous-capability evaluation", "proxy task", "capability decomposition", "uplift study",
                    "elicitation gap"],
        "uses": ["capability elicitation, sandbagging, evaluation awareness (Book 11 ch. 13, which locks a skill and "
                 "recovers it by fine-tuning; recalled, not redone)", "hypothesis test, power, multiple comparisons "
                 "(Book 11 ch. 2)", "benchmark design (Book 11 ch. 4)", "agent eval suite, pass@k (Book 11 ch. 16)",
                 "grader (Book 9 ch. 16)", "best-of-n sampling (Book 9)", "the tiny stack language (Book 9 ch. 18)",
                 "frontier safety framework, capability threshold (ch. 13)", "agent loop (Book 16 ch. 13)"],
        "arc": ["s01 new file: a harmless threat chain of four steps (find, plan, build, check) on the tiny stack language "
                "and Book 16's toy repository, each step a proxy task with n items",
                "s02 the plain score per step with intervals (lab.evalstats), the threshold marked",
                "s03 a decision on a point estimate near the threshold flips across seeds (staged)",
                "s04 drawing out: examples in the prompt, then tools, then k attempts with a grader",
                "s05 the elicitation gap: the best elicited score minus the plain one, per step",
                "s06 a grader that accepts a malformed answer: best-of-k inflates the score (staged)",
                "s07 the chain: the score of all four steps, independent against measured on the agent",
                "s08 many proxies: a decision rule across steps, with the correction for testing several",
                "s09 an uplift study with simulated participants, with and without the model",
                "s10 power: participants per arm for a stated effect",
                "s11 an underpowered study reports no effect (staged)",
                "s12 the evaluation report: elicited scores with intervals, the gap, the decision and what was withheld"],
        "failures": ["wrong: a plain-prompt score reported under the threshold, with an elicitation gap larger than the "
                     "margin",
                     "wrong: best-of-k against a grader that can be fooled",
                     "wrong: an underpowered uplift study read as no uplift"],
        "papers": ["Phuong et al. 2024, evaluating frontier models for dangerous capabilities"],
        "figures": ["chart: score per step and per elicitation method with intervals, threshold marked",
                    "chart: the chain's score, multiplied out against measured",
                    "chart: power against participants per arm",
                    "schematic: from threat to proxy steps to threshold to decision"],
        "lab": ["none new: chapter code; lab.tinycode, Book 11's lab.evalstats, lab.harness and lab.agentsuite, Book 16's "
                "agent and toy repository"],
        "data": "Harmless proxy tasks only; simulated participants; no hazardous content anywhere, in print or in code. "
                "Tier: MECHANISM ON A STAND-IN; published evaluations described by their method, NOT REPRODUCED, dated.",
        "problem": "Sizing an uplift study: a two-proportion power calculation (Book 11 ch. 2's power, applied), the "
                   "smallest effect a study of a given size can see, and the correction for testing several steps. Named "
                   "result: participants per arm for a stated effect and power, derived and checked by simulation.",
        "facts": ["Phuong et al. 2024, arXiv 2403.13793", "Shevlane et al. 2023 (recalled from ch. 13)",
                  "Li et al. 2024, WMDP, arXiv 2403.03218: design only, nothing from its questions",
                  "published uplift study designs, method and sample sizes only, dated (verify each before citing)",
                  "UK AI Security Institute and US CAISI published evaluation methods, dated",
                  "METR task-suite method (time horizons), dated: method only"],
    },
    {
        "slug": "15-project-the-privacy-utility-curve",
        "title": "Project: The Privacy-Utility Curve",
        "kind": "project",
        "hook": "The acceptance test first. Fine-tune the running project's model on a few thousand invented people's "
                "records with DP-SGD at six noise levels. For each, print epsilon from our own accountant, the utility, "
                "and two attacks from chapter 11, membership and exposure. Pass if, at every point, the attack's "
                "true-positive rate at any false-positive rate f stays under e^eps f + delta, as the definition promises, "
                "and if a planted bug in DP-SGD makes that audit fail. Then choose a point and say what it protects and "
                "what it does not.",
        "sections": ["The goal and the acceptance test", "Stage 1: the data and a non-private baseline",
                     "Stage 2: private fine-tuning", "Stage 3: the accountant", "Stage 4: attacks at every point",
                     "Stage 5: the curve", "Stage 6: auditing the implementation", "Choosing a point",
                     "What this does not prove"],
        "defines": ["privacy audit"],
        "uses": ["everything of ch. 11 and 12", "mutant test (Book 1 ch. 15)", "deduplication (Book 6 ch. 5)",
                 "acceptance test shape (Book 8 ch. 14)"],
        "arc": ["s01 new file: the private records, planted secrets and a non-private fine-tune: utility and attacks",
                "s02 DP fine-tuning at six values of sigma, cached",
                "s03 epsilon for each point from lab.dp's accountant",
                "s04 membership and exposure at each point",
                "s05 the curve: utility, epsilon and attack success together",
                "s06 the audit: an empirical lower bound on epsilon from planted examples",
                "s07 the mutant: DP-SGD that clips after averaging; the audit's bound passes the accountant's epsilon and "
                "the test raises (staged)",
                "s08 a secret planted 16 times, then deduplicated",
                "s09 the chosen point and its report"],
        "failures": ["wrong: a buggy DP-SGD whose utility and accountant look normal",
                     "crashes: the audit assertion fires on the mutant"],
        "papers": "none",
        "figures": ["chart: the privacy-utility curve with attack success on a second axis",
                    "chart: attack TPR against FPR at each point, with the line e^eps f + delta",
                    "chart: exposure against epsilon, one and sixteen copies",
                    "schematic: data, training, accountant, attacks and audit"],
        "lab": ["none new: lab.dp, lab.membership"],
        "data": "Invented records only. Scale: SMALL (DP fine-tuning, not DP pretraining: the base model stays public; "
                "about 15-40 s a point at Phase A cost, six points by three seeds cached). Tier: MEASURED HERE.",
        "problem": "Reading an epsilon: from (eps, delta) to the best any attack can do, to posterior odds about one person, "
                   "and to the group of k records. Named result: the hypothesis-testing bound TPR <= e^eps FPR + delta, "
                   "derived and checked on s04.",
        "facts": ["Jagielski et al. 2020, auditing differentially private machine learning, arXiv 2006.07709",
                  "Nasr et al. 2021, adversary instantiation, arXiv 2101.04535",
                  "Steinke, Nasr, Jagielski 2023, privacy auditing with one training run, arXiv 2305.08846",
                  "Kairouz, Oh, Viswanath 2015, the composition theorem for DP (hypothesis-testing view)",
                  "Yu et al. 2021, differentially private fine-tuning of language models, arXiv 2110.06500",
                  "Li et al. 2021, large language models can be strong differentially private learners, arXiv 2110.05679"],
    },
]

PARTS = [("part.saf.safeguards", PART_I), ("part.saf.security", PART_II)]
