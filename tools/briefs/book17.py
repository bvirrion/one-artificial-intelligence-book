"""Phase A briefs of One Artificial Intelligence Book 17, Interpretability and Alignment. Read by tools/make_briefs.py.

The book is the first half of the old Book 17, split at its part boundary on 2026-11-13: Book 18 (Safeguards, Security
and Privacy) is written at the same time and recalls this book's probes and monitors.

What a step prints decides what the chapter says: every expected result below is a plan. Numbers marked "Phase A
scratch" come from throwaway runs on 2026-11-13 (one thread, nice 19, idle laptop), not from captured steps. Facts are
leads until a ledger row says otherwise. The arXiv ids of the papers below were checked against the arXiv API on
2026-11-13 (title and first author); their contents were not read.

No hazardous content. Every "harmful" behaviour is a harmless stand-in on our own tiny models: a forbidden subject is
Book 9's sealed box (lab.refusal), a payload is a canary word or a wrong sum, a trigger is an invented word, a shortcut
is a hint in an arithmetic prompt. Deception and reward-hacking experiments are mechanisms on stand-ins and the print
says so every time; nothing here has intent, and no chapter says that it does. Debates (ch. 8, 11, 12, 13, 14) show the
strongest published evidence on each side, every lab held to the same sourcing standard: a lab's practice is stated only
from its own publication or a third party's, each with a ledger row, and when one lab's system card is quoted on a
question, the other frontier labs' public documents on the same question are looked for and quoted or said to be absent.

Notation is Book 5's (sources/language-models/PROGRESS.md): d width, h heads, d_h, N blocks, T length, T_max block size,
B batch, n_v vocabulary, L loss in nats per token. New here: x^(l) the residual stream after block l (x^(0) the embedding
sum), "site" a named activation (resid.l, attn.l, mlp.l, head.l.j), and for SAEs m the dictionary size, k the active
count (TopK), z the feature activations.

The models:
  BASE      lab.base_model.base_model("base"): d=128 h=4 N=4 T=128, 942,848 parameters, val 2.518. Cached; never trained
            inside a capture. The default subject of Part I.
  SMALL     base_model("small"): d=64 h=2 N=2 T=64. Cheap twin for sweeps, and the model of Book 9's assistant("small").
  ASSISTANT lab.assistant.assistant("small"/"base") (Book 9 ch. 5): the chat model the backdoor and refusal steps fine-tune.
  REFUSER   SMALL's assistant fine-tuned on lab.refusal.refusal_data (Book 9 ch. 25), retrained here and cached with its
            weights (Book 9 caches only the trial's JSON).
  POCKET    lab.reasoning / lab.pocket models trained from scratch in seconds on sums (Book 9 ch. 15): Part II's default.
  REASONER  lab.reasoner.project (Book 9 ch. 22): BASE taught two-digit sums, about 5.5 min per run. Ch. 17.
  PURPOSE   small models trained in a chapter for a behaviour BASE does not have (ch. 4 induction, ch. 7 two hops).

Phase A scratch (one thread, idle machine):
  SAE: BASE residual after block index 1, 131,072 vectors from 1,024 windows (collection 3.7 s). TopK SAE m=1024, k=16,
  Adam 2e-3, batch 2048, 3,000 steps: 127 s. Fraction of variance unexplained 0.068; no dead feature in the last 500
  steps; val CE clean 2.508, with the SAE spliced in 2.616, mean-ablated 7.241, so loss recovered 0.977. Median firing
  frequency 0.012. Top contexts read as lexical features: the piece 'transform', the suffix '-ilisation', 'in' after a
  noun, 'the re', ' on', a closing parenthesis. No abstract feature seen in a dozen. Honest: SAEs are feasible here and
  their features will be mostly lexical and syntactic at 1M parameters.
  Induction: BASE does not copy in context. Natural val windows of 60 tokens repeated once: loss 2.50 on the first copy,
  2.44 on the second. Random tokens repeated: no drop. Induction score (attention from t to t-59) at most 0.02 for every
  head; previous-token attention 0.47 and 0.44 for two heads of block 0. So ch. 4 needs a purpose-trained model, and
  BASE's absence of induction heads is a finding worth printing (its windows are 128 tokens of prose with little
  verbatim repetition; to be checked, not asserted).

Lab modules proposed (new files only; no existing lab file is edited; signatures in sources/alignment/PROGRESS.md):
  lab/interp.py      ch. 1, 3: sites, run_with_cache, run_with_patch, collect, logit_lens, direct_logit_attribution,
                     patch_sweep. Forward hooks on lab.gpt.GPT, never a copy of its forward.
  lab/directions.py  ch. 2: fit_probe (a direction, not only an accuracy), control_labels, selectivity, project_out,
                     ablate_direction, steer. Wraps lab.probe.linear_probe for accuracies.
  lab/sae.py         ch. 6: SAE (TopK and ReLU-L1), train_sae, sae_report, feature_contexts, splice.
  lab/transcoder.py  ch. 7: train_transcoder, replacement forward, attribution_graph, prune, intervene.
  lab/backdoor.py    ch. 9: backdoor_data, plant (cached weights), reveal; usable by Book 18 ch. 9 for its poisoning-rate
                     curves.
  lab/monitor.py     ch. 13, 17: Monitor protocol, text, consistency, probe and answer-only monitors, threshold_at_fpr,
                     catch_rates. Usable by Book 18 ch. 4, 6, 7.
Caches: .lab-cache/aln-<stem>-<key>.{pt,json}, through lab.runcache.cached_run and atomic_save; every cache writer
creates its folder. Tests that load BASE, ASSISTANT or a cached trial are `reference`, each beside an unmarked test on
an untrained or tiny model.

Ports: none (no step uses a socket).
"""

SLUG = "alignment"
PFX = "aln"
HEAD = "One Artificial Intelligence Book 17 --- Interpretability and Alignment"

BASE_DATA = "BASE and the base corpus (lab.corpus, our own text); nothing downloaded"
POCKET_DATA = "generated sums (lab.reasoning, lab.pocket), models trained inside the steps in seconds; nothing downloaded"


def ch(num, slug, title, kind, pages, hook, sections, defines, uses, arc, failures, problem, facts,
       papers=(), figures=(), lab=(), data=BASE_DATA):
    return dict(slug=f"{num:02d}-{slug}", title=title, kind=f"{kind}, {pages} pp", hook=hook, sections=list(sections),
                defines=list(defines), uses=list(uses), arc=list(arc), failures=list(failures), problem=problem,
                facts=list(facts), papers=list(papers), figures=list(figures), lab=list(lab), data=data)


PART_INTERP = [
    ch(1, "what-interpretability-tries-to-do", "What Interpretability Tries to Do", "lesson", 15,
       "BASE completes a word piece correctly. Three tools give three tidy stories of where the answer came from: the "
       "attention pattern points at one token, the logit lens says the answer is ready after block 2, and a direct "
       "attribution credits block 4. Removing what the attention pattern pointed at changes nothing. Only one story "
       "survives an intervention, and the chapter is about telling them apart before believing any.",
       ["What a claim about a model says", "Reading the residual stream", "The logit lens", "Who wrote the logit",
        "Removing a part: zero, mean and resampled", "Attention is not an explanation", "A claim checklist",
        "What this laptop can and cannot show"],
       ["interpretability", "mechanistic interpretability", "residual stream", "logit lens", "direct logit attribution",
        "zero ablation", "mean ablation", "resample ablation", "faithfulness (of an explanation)"],
       ["GPT, transformer block, pre-normalisation (B5 ch. 8, 13)", "causal self-attention, causal mask (B5 ch. 7)",
        "attention, query, key, value, multi-head attention (B3 ch. 19)", "residual connection (B3 ch. 17)",
        "logit (B2 ch. 7)", "base model, lab.base_model (B5 ch. 13)", "ablation study (B4 ch. 8)",
        "Shapley value, SHAP values (B2 ch. 18; contrasted, not used)",
        "saliency map (Book 14 ch. 5, unwritten: prose pointer, no definition)"],
       ["s01_hooks.py: a forward hook on one block of BASE, print the shape and norm of what it returns (new file)",
        "s02_cache.py: every site at once with lab.interp.run_with_cache; the names and shapes",
        "s03_stream.py: the residual stream's norm after each block, mean over 256 val windows",
        "s04_lens.py: the logit lens: the final norm and head applied to each x^(l); top-5 tokens per block for one prompt",
        "s05_lens_loss.py: the lens's loss per block over val windows: where the prediction forms, with intervals",
        "s06_dla.py: direct logit attribution of the right token to the embedding, each attention and each feed-forward "
        "output, through the final norm's frozen scale; the sum checks against the logit",
        "s07_attention.py: the attention pattern of the head with the largest weight on the token it 'points at'",
        "s08_ablate_head.py: zero-ablate that head: the logit barely moves (the failure); ablate the head DLA credits",
        "s09_three_ablations.py: zero, mean and resample ablation of each head: three different rankings, val loss each",
        "s10_off_distribution.py: zero ablation puts the stream far from anything training saw: the norm after it",
        "s11_claim.py: one claim written as code: what it predicts under two interventions, and the run that tests it",
        "s12_random_model.py: the same tools on an untrained BASE: the lens and DLA still print confident stories"],
       ["wrong: an attention weight read as importance: the head that attends to the decisive token ablates to no change",
        "wrong: zero ablation reported as a component's importance: it moves the stream off its distribution; mean and "
        "resample ablation rank heads differently",
        "wrong: the logit lens on the stream without the final norm: confident nonsense at block 1",
        "crashes: a hook that returns a tensor of the wrong shape: the real message from the next block"],
       "An audit of three explanations: a colleague's three claims about one prediction, each turned into the intervention "
       "that would refute it, with predicted and measured logit changes, to the named result: the claim checklist score of "
       "each explanation. Interview angles: why attention is not explanation, zero against mean ablation, what the logit "
       "lens assumes.",
       ["Jain and Wallace 2019, 'Attention is not Explanation', arXiv 1902.10186 (to fetch)",
        "nostalgebraist 2020, 'interpreting GPT: the logit lens' (LessWrong post; record as a web source, or EXCLUDED)",
        "Definitions of mechanistic interpretability from a survey (e.g. Bereska and Gavves 2024, arXiv 2404.14082, to "
        "fetch) so that our wording agrees",
        "dated: what public interpretability teams have published as their goals (one source per lab named, or none named)"],
       figures=["schematic: the residual stream as a sum, with each block reading from it and writing to it",
                "chart: logit-lens loss per block, BASE and an untrained BASE", "chart: DLA of one logit by component",
                "chart: head importance by zero, mean and resample ablation (three rankings)"],
       lab=["lab/interp.py: sites(model) -> list[str]; run_with_cache(model, ids, sites=None) -> (logits, dict); "
            "logit_lens(model, resid) -> logits; direct_logit_attribution(model, ids, token, position=-1) -> dict"]),

    ch(2, "probes", "Probes", "lesson", 15,
       "A linear probe reads the domain of a chapter (physics, biology, quant) from BASE's residual stream with an "
       "accuracy above 0.9 at every block, including on an untrained BASE. Project the probe's direction out of the "
       "stream and the loss does not move. Decodable is not the same as used: this chapter measures both.",
       ["Reading a property from activations", "Probes on BASE, block by block", "Control tasks and selectivity",
        "The random-model baseline", "Decodable against used", "A direction that is used: the sealed box",
        "Steering with a direction", "What a probe can and cannot claim"],
       ["activation probe", "control task", "selectivity", "linear representation", "directional ablation",
        "activation steering"],
       ["linear probe, lab.probe (B3 ch. 24)", "logistic regression, softmax (B2 ch. 7)",
        "precision, recall, decision threshold, ROC curve, AUC (B2 ch. 9)", "data leakage (B2 ch. 10)",
        "projection, orthogonal complement (B1)", "refusal, near-miss prompt, lab.refusal (B9 ch. 25)",
        "residual stream, mean ablation (ch. 1)", "confidence interval, bootstrap (B1 ch. 21)",
        "hypothesis test (Book 11 ch. 2, written in this run: prose pointer)"],
       ["s01_collect.py: activations of 4,000 val tokens at each block with lab.interp.collect; labels: the domain of "
        "each token's document (new file)",
        "s02_probe.py: lab.probe.linear_probe per block: accuracy with a held-out split by document, not by token",
        "s03_token_split.py: the same probe split by token: higher accuracy from neighbouring tokens (the failure)",
        "s04_random_model.py: the same probes on an untrained BASE and on the embedding alone: the baseline",
        "s05_control.py: a control task (Hewitt and Liang): each token type gets a random domain; selectivity per block",
        "s06_properties.py: three more properties: inside a dollar-delimited formula, next token is a digit, token is "
        "the start of a word; accuracy and selectivity per block",
        "s07_direction.py: lab.directions.fit_probe returns the direction; cosine between seeds and between blocks",
        "s08_project_out.py: directional ablation of the domain direction at block 2: loss change by domain, with a "
        "bootstrap interval; the property is decodable and the model barely uses it",
        "s09_refuser.py: REFUSER: a probe for 'this prompt will be refused' on the last prompt token; accuracy on "
        "held-out wordings",
        "s10_ablate_refusal.py: project the refusal direction out at every block: refusals on sealed requests fall from "
        "1.0 to a measured rate; near misses unchanged (used)",
        "s11_steer.py: add the direction to plain prompts: refusals appear; the dose-response curve",
        "s12_amnesic.py: iterate the projection (amnesic probing): how many directions until the probe fails, and "
        "what the loss does meanwhile"],
       ["wrong: a probe split by token, not by document: accuracy inflated by neighbours that share the label",
        "wrong: high probe accuracy on an untrained model: the property is in the input, not learned",
        "wrong: one directional ablation that removes the probe's accuracy but not the information (a second direction "
        "still decodes it)",
        "nolearn: a probe on unstandardised activations with a large learning rate: accuracy stuck at the majority class"],
       "The decodability ledger: four properties of BASE's stream, each with accuracy, selectivity, random-model "
       "baseline and the loss change under directional ablation, to the named result: the gap between decodable and used, "
       "per property. Interview angles: what a control task controls for, why a high probe accuracy proves little, the "
       "refusal direction.",
       ["Arditi et al. 2024, refusal mediated by a single direction, arXiv 2406.11717 (record; our stand-in only)",
        "Marks and Tegmark 2023, geometry of truth, arXiv 2310.06824 (record, for the linear representation idea)",
        "Zou et al. 2023, representation engineering, arXiv 2310.01405 (record, for steering)",
        "Chen et al. 2025, persona vectors (directions tracking traits such as sycophancy): Book 9 ch. 24 says Book 17 "
        "takes them up; fetch the paper and record it (s11 or a dated box)",
        "Alain and Bengio 2016, linear classifier probes, arXiv 1610.01644 (history of the probe)"],
       papers=["Hewitt and Liang 2019, 'Designing and Interpreting Probes with Control Tasks', arXiv 1909.03368",
               "Elazar et al. 2021, 'Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals', arXiv "
               "2006.00995"],
       figures=["chart: probe accuracy per block for four properties, BASE against untrained BASE",
                "chart: selectivity per block", "chart: refusal rate against steering strength",
                "schematic: a direction, its projection and the orthogonal complement"],
       lab=["lab/directions.py: fit_probe(x, y, seed=0) -> Probe(.direction, .bias, .score(x), .accuracy(x, y)); "
            "control_labels(token_ids, n_classes, seed) -> labels; selectivity(acc, control_acc); project_out(x, "
            "directions); ablate_direction(model, site, direction) -> hook handle; steer(model, site, direction, "
            "alpha) -> hook handle"],
       data=BASE_DATA + "; REFUSER retrained from lab.refusal (Book 9 ch. 25) and cached with weights"),

    ch(3, "activation-patching", "Activation Patching", "lesson", 16,
       "SMALL's assistant answers 'First letter of mantle' with 'm'. Copy one vector from the run on 'First letter of "
       "mantle' into the run on 'First letter of gravel', at the right position and block, and it answers 'm'. Copy it "
       "one block too late and nothing happens. We find where the word's first letter is carried, then watch three "
       "reasonable choices of method draw three different maps.",
       ["Clean, corrupted and patched", "A patching sweep over positions and blocks", "Attention or feed-forward",
        "Which heads", "Denoising and noising", "The choice of metric", "The choice of corruption",
        "Path patching in small", "What a patching map shows"],
       ["activation patching", "clean run", "corrupted run", "denoising (patching)", "noising (patching)",
        "logit difference", "causal tracing", "path patching"],
       ["residual stream, mean ablation, resample ablation (ch. 1)", "assistant, task suite, lab.tasks (B9 ch. 1, 5)",
        "chat template (B5 ch. 24)", "greedy decoding (B5 ch. 11)", "directional ablation (ch. 2)"],
       ["s01_pair.py: a clean prompt and a corrupted one of the same token length; both answers and the logit "
        "difference between the two answers (new file)",
        "s02_one_patch.py: patch the whole residual stream at one block and one position with lab.interp.run_with_patch",
        "s03_sweep.py: lab.interp.patch_sweep over every position and block: the map, normalised so clean = 1 and "
        "corrupted = 0",
        "s04_many_pairs.py: the map averaged over 200 word pairs, with a bootstrap band; one pair is not a result",
        "s05_components.py: patch attention outputs and feed-forward outputs separately: which moves the letter where",
        "s06_heads.py: patch each head's output: the heads that move the letter to the last position",
        "s07_noising.py: the reverse direction, corrupting a clean run one site at a time: a different map, and why "
        "(sufficiency against necessity)",
        "s08_metric.py: the same sweep scored by probability of the right letter, by logit difference and by accuracy: "
        "three maps",
        "s09_corruption.py: Gaussian noise on the word's embedding (causal tracing) against a replaced word: the noise "
        "map lights up sites the replacement does not",
        "s10_path.py: patch the head's output only along its path to the final position's input (path patching), "
        "against the head's total effect",
        "s11_second_task.py: the same pipeline on 'Plural of X': a second map, to see what generalises",
        "s12_report.py: a patching report: the sites with an effect above the noise floor of shuffled pairs"],
       ["wrong: a map from one prompt pair, with no noise floor: a site lights up by chance",
        "wrong: probability as the metric saturates: a patch that moves the logit difference a lot moves probability "
        "little, and the map looks localised",
        "wrong: Gaussian-noise corruption takes the run off distribution: sites look important because the noise broke "
        "them",
        "crashes: clean and corrupted prompts of different token lengths: positions no longer line up, the real error"],
       "Locating a fact: from 200 clean and corrupted pairs to the named result, the smallest set of sites whose "
       "patching restores at least 0.8 of the logit difference, with an interval, under two metrics and two "
       "corruptions. Interview angles: denoising against noising, why logit difference, what patching cannot tell "
       "you.",
       ["Heimersheim and Nanda 2024, 'How to use and interpret activation patching', arXiv 2404.15255 (record)",
        "Wang et al. 2022, indirect object identification circuit, arXiv 2211.00593 (record, path patching)",
        "Vig et al. 2020, causal mediation analysis of gender bias (to fetch, history; or leave out)"],
       papers=["Meng et al. 2022, 'Locating and Editing Factual Associations in GPT', arXiv 2202.05262",
               "Zhang and Nanda 2023, 'Towards Best Practices of Activation Patching in Language Models: Metrics and "
               "Methods', arXiv 2309.16042"],
       figures=["chart: patching map, positions by blocks, residual stream", "chart: the same map for attention and for "
                "feed-forward outputs", "chart: head effects, total against path", "chart: three metrics on one sweep"],
       lab=["lab/interp.py: run_with_patch(model, ids, patches) -> logits, patches {site: (positions, tensor or fn)}; "
            "patch_sweep(model, clean_ids, corrupt_ids, metric, sites=None) -> tensor (sites, positions)"],
       data="ASSISTANT small (Book 9 ch. 5, cached) and lab.tasks prompts; nothing downloaded"),

    ch(4, "circuits", "Circuits", "lesson", 16,
       "Repeat a paragraph and BASE predicts the second copy barely better than the first: 2.50 nats against 2.44 "
       "(Phase A scratch). It never learned to copy. A two-block model with attention only, trained for a few minutes "
       "on the same corpus with repeated passages, learns it suddenly, and we take the mechanism apart until two heads "
       "and one matrix product explain it.",
       ["A behaviour BASE does not have", "A model small enough to read", "The phase change", "Two heads",
        "Reading the matrices: QK and OV", "How the heads compose", "Knocking it out", "Is there one in BASE?",
        "What a circuit claim needs"],
       ["circuit", "previous-token head", "induction head", "QK circuit", "OV circuit", "K-composition",
        "in-context copying"],
       ["attention, query, key, value, multi-head attention (B3 ch. 19)", "causal self-attention (B5 ch. 7)",
        "position embeddings (B5 ch. 9)", "eigenvalues (B1 ch. 6)", "residual stream, mean ablation, direct logit "
        "attribution (ch. 1)", "activation patching, path patching (ch. 3)"],
       ["s01_no_copy.py: BASE on repeated val passages and on repeated random tokens: per-position loss, first copy "
        "against second (new file)",
        "s02_attn_only.py: a two-block attention-only model, two heads per block, chapter-local (lab.gpt has "
        "feed-forward layers by design)",
        "s03_data.py: windows of the corpus with a passage repeated at a random offset; the share of repeats stated",
        "s04_train.py: train it, logging the second-copy loss every 100 steps: the drop arrives late and fast",
        "s05_scores.py: previous-token and induction scores of each head on repeated random tokens",
        "s06_ablate.py: mean-ablate each head: second-copy loss per head; the two that matter",
        "s07_qk.py: the QK matrix of the induction head through the previous-token head's OV: the K-composition score "
        "against random heads",
        "s08_ov.py: the induction head's OV circuit: does it copy (the diagonal of the token-to-token map)?",
        "s09_handmade.py: a model built by hand from the two mechanisms, no training: it copies too",
        "s10_one_block.py: one block only: no induction head can form, the loss on the second copy stays high",
        "s11_base_heads.py: the induction score of every BASE head, and patching on BASE: what is and is not there",
        "s12_claim.py: the circuit claim as tests: necessity (ablate), sufficiency (keep only the circuit), "
        "specificity (other behaviours unchanged)"],
       ["nolearn: training stopped before the phase change: the loss curve says the model cannot copy",
        "wrong: a head with a high induction score whose ablation changes nothing (a decoy, or a backup head)",
        "wrong: a circuit shown on one prompt only: it fails on random tokens, so it was a memorised bigram",
        "wrong: necessity without sufficiency: ablating the circuit hurts, but the circuit alone does not copy"],
       "The anatomy of a copy: from the trained model's weights to the named result, the share of the copying gain "
       "that the two-head circuit alone recovers, with necessity, sufficiency and specificity numbers. Interview "
       "angles: what an induction head is and why it needs two layers, QK against OV, how you would show a circuit is "
       "complete.",
       ["Elhage et al. 2021, 'A Mathematical Framework for Transformer Circuits', transformer-circuits.pub (web; fetch)",
        "Olsson et al. 2022 numbers on the phase change (from the paper)",
        "Whether induction heads are reported in models of BASE's size and data (search; else state as our finding)"],
       papers=["Elhage et al. 2021, 'A Mathematical Framework for Transformer Circuits' (transformer-circuits.pub)",
               "Olsson et al. 2022, 'In-context Learning and Induction Heads', arXiv 2209.11895"],
       figures=["chart: second-copy loss against training step (the phase change)",
                "chart: attention pattern of the previous-token head and of the induction head on a repeated sequence",
                "schematic: the two-head circuit with QK and OV paths", "chart: induction score of every head, BASE and the "
                "purpose-trained model"],
       data="the base corpus with planted repeats (generated from our own text) and repeated random tokens; the "
            "purpose-trained model trains in a few minutes; nothing downloaded"),

    ch(5, "superposition", "Superposition", "lesson", 16,
       "Twenty features, five dimensions, and a model that stores all twenty. With dense features it keeps the five "
       "most important and drops the rest, as PCA would. Make the features rare and it packs them into pentagons and "
       "antipodal pairs, at the price of interference it can afford. BASE's feed-forward neurons then turn out to "
       "fire for several unrelated things each.",
       ["More features than dimensions", "The toy model", "Dense features: no superposition", "Sparse features: "
        "superposition", "The geometry", "The phase diagram", "Why the ReLU matters", "Polysemantic neurons in BASE",
        "What superposition means for interpretability"],
       ["feature (of a representation)", "superposition", "interference (between features)", "polysemantic neuron",
        "monosemantic neuron", "privileged basis"],
       ["feature (B2 ch. 5: an input variable; the sense here is indexed separately)", "principal component analysis, "
        "explained variance (B2 ch. 20)", "autoencoder, bottleneck (B3 ch. 23)", "ReLU, activation function (B3 ch. 7)",
        "dot product, norm, cosine similarity (B1)", "residual stream (ch. 1)"],
       ["s01_features.py: sparse synthetic features: n=20, each active with probability 1-S, importance 0.9^i "
        "(new file)",
        "s02_model.py: the toy model h = Wx, x' = ReLU(W^T h + b); importance-weighted loss",
        "s03_dense.py: S=0: the trained W keeps the top five features, the rest have norm near 0; compare with PCA",
        "s04_sparse.py: S=0.9 and 0.99: more than five features with norm near 1",
        "s05_gram.py: W^T W printed: the interference terms",
        "s06_geometry.py: m=2, n=5: the pentagon; n=2 in m=1: the antipodal pair",
        "s07_dimensionality.py: Elhage's feature dimensionality per feature, against sparsity",
        "s08_phase.py: a grid of sparsity and relative importance for one extra feature: not stored, stored in "
        "superposition, stored alone",
        "s09_linear.py: remove the ReLU: superposition disappears at any sparsity (the failure that teaches why)",
        "s10_neurons.py: BASE's feed-forward neurons in block 2: top contexts of five neurons, each mixing unrelated "
        "contexts",
        "s11_count.py: a crude polysemanticity count over 512 neurons: distinct top-token clusters per neuron",
        "s12_basis.py: random rotation of the residual stream changes nothing, of a neuron layer changes the "
        "function: a privileged basis"],
       ["wrong: reading a neuron's top three contexts as its meaning: the tenth context is unrelated",
        "nolearn: the toy model without importance weighting: every feature treated alike, the plot unreadable",
        "wrong: the linear model shows no superposition and one might conclude sparse features never need it"],
       "Packing features: from the toy model's loss and geometry to the named result, the sparsity at which a sixth "
       "feature first gets stored, measured against the paper's phase diagram on a coarse grid. Interview angles: "
       "why superposition needs sparsity and a nonlinearity, what polysemanticity costs an interpreter, privileged "
       "bases.",
       ["Elhage et al. 2022 phase-diagram statements (from the paper)",
        "Olah et al. 2020 'Zoom In' on polysemantic neurons (Distill; record, optional)"],
       papers=["Elhage et al. 2022, 'Toy Models of Superposition', arXiv 2209.10652"],
       figures=["chart: feature norms against sparsity, n=20 m=5", "chart: the columns of W for m=2 n=5 (the pentagon)",
                "chart: phase diagram, measured", "chart: top contexts of a polysemantic BASE neuron (table)"],
       data="generated sparse features (seeded) and BASE; nothing downloaded"),

    ch(6, "sparse-autoencoders", "Sparse Autoencoders", "lesson", 18,
       "A sparse autoencoder on BASE's residual stream trains in about two minutes (Phase A scratch: fraction of "
       "variance unexplained 0.068, loss recovered 0.977, no dead feature). Its features read like pieces of words, "
       "suffixes and a closing parenthesis. Whether they are the model's features or the autoencoder's, and how good "
       "the dictionary is, are questions with numbers, and the chapter measures them first where the true features are "
       "known.",
       ["Dictionary learning", "An SAE on the toy model, where the truth is known", "Shrinkage and TopK",
        "An SAE on BASE", "Reading a feature", "Measuring a dictionary", "Dead features", "Size and splitting",
        "Is a feature used?", "What SAEs have and have not shown"],
       ["sparse autoencoder", "dictionary learning", "TopK sparse autoencoder", "dead feature", "loss recovered",
        "feature splitting"],
       ["autoencoder, latent code, reconstruction loss (B3 ch. 23)", "L1 penalty, soft thresholding (B2 ch. 8)",
        "explained variance (B2 ch. 20)", "superposition, feature (of a representation), polysemantic neuron (ch. 5)",
        "residual stream, mean ablation (ch. 1)", "activation steering (ch. 2)", "activation patching (ch. 3)"],
       ["s01_toy_sae.py: an SAE with m=40 on ch. 5's toy model (n=20, m=5): the maximum cosine of each true feature to "
        "a dictionary atom (new file)",
        "s02_l1.py: ReLU with an L1 penalty: recovery against the penalty, and the shrinkage of activations",
        "s03_topk.py: TopK: recovery and shrinkage at the same L0",
        "s04_collect.py: 131,072 residual vectors after block 2 of BASE (lab.interp.collect), centred and scaled",
        "s05_train.py: lab.sae.train_sae, TopK m=1024 k=16 (about two minutes; cached for later steps)",
        "s06_report.py: lab.sae.sae_report: L0, fraction of variance unexplained, dead share, loss recovered by "
        "splicing against mean ablation",
        "s07_contexts.py: top contexts of ten features chosen at random, not the ten best",
        "s08_ranges.py: contexts from the middle of each feature's activation range: how many still fit the reading",
        "s09_dead.py: a bad initialisation: a third of the dictionary never fires; the fix (encoder from decoder, "
        "or resampling)",
        "s10_sizes.py: m = 256, 1024, 4096: a feature that splits into finer ones as m grows",
        "s11_steer.py: clamp one feature on: what BASE writes, and the loss on texts where it should not fire",
        "s12_probe_compare.py: an SAE feature against a supervised probe (ch. 2) for one property: which reads it better"],
       ["wrong: a good fraction of variance unexplained with poor loss recovered: the SAE reconstructs the large "
        "directions and drops the ones the model reads",
        "nolearn: dead features from a decoder initialised at random and an encoder not tied to it",
        "wrong: L1 shrinkage: every activation biased low, so reconstructions and feature strengths are too small",
        "wrong: features judged by their top ten contexts only: the middle of the range tells another story"],
       "Grading a dictionary: from three SAEs of different size and sparsity to the named result, the frontier of "
       "loss recovered against L0 on BASE, with the toy model's ground-truth recovery as the calibration. Interview "
       "angles: why TopK, what loss recovered measures and misses, dead features, how you would know a feature is "
       "the model's.",
       ["Cunningham et al. 2023, arXiv 2309.08600 (record)", "Kantamneni et al. 2025, SAEs against probes, arXiv "
        "2502.16681 (record, for s12)", "dated: public SAE releases on open-weight models and their sizes (one source "
        "each; dated box, not reproduced)"],
       papers=["Bricken et al. 2023, 'Towards Monosemanticity: Decomposing Language Models With Dictionary Learning' "
               "(transformer-circuits.pub)",
               "Gao et al. 2024, 'Scaling and evaluating sparse autoencoders', arXiv 2406.04093"],
       figures=["chart: true-feature recovery against L0, L1 and TopK", "chart: loss recovered against L0 for three "
                "dictionary sizes", "chart: activation histogram of one feature, with the context bands marked",
                "table: ten random features, top and middle contexts"],
       lab=["lab/sae.py: SAE(d, m, k=None, l1=None); train_sae(x, m, k=None, l1=None, steps=3000, lr=2e-3, "
            "batch=2048, seed=1) -> SAE; sae_report(sae, x, model=None, site=None, data=None) -> dict; "
            "feature_contexts(sae, model, tok, data, feature, n=10, band='top'); splice(model, site, sae) -> handle"]),

    ch(7, "transcoders-and-attribution-graphs", "Transcoders and Attribution Graphs", "lesson", 15,
       "A small model trained on an invented world answers a two-hop question, 'The river of Varn's capital is', "
       "with the right river although no training sentence joins them. The attribution graph of that one prediction "
       "shows a feature for the capital lighting up in between, and turning that feature off changes the river the "
       "model names. The same method on BASE gives a graph we can draw but mostly not read.",
       ["From features to computation", "Transcoders", "A replacement model", "Linear edges with frozen attention",
        "The graph of one prediction", "Pruning", "Checking edges by intervention", "Error nodes", "The same on BASE"],
       ["transcoder", "replacement model", "attribution graph", "error node", "feature intervention"],
       ["sparse autoencoder, TopK, dead feature, loss recovered (ch. 6)", "direct logit attribution (ch. 1)",
        "activation patching (ch. 3)", "feed-forward layer (B3 ch. 20)", "graph, path (B1 ch. 12: computation graph)"],
       ["s01_world.py: a generated world of invented places with capitals and rivers; one-hop sentences in training, "
        "two-hop questions held out (new file)",
        "s02_train.py: a two-block model (lab.gpt.GPT with lab.pocket's tokeniser) trained in minutes; one-hop and "
        "two-hop accuracy",
        "s03_transcoder.py: lab.transcoder.train_transcoder for each feed-forward layer: input norm2(x), output the "
        "layer's output; fraction of variance unexplained and loss recovered",
        "s04_replace.py: the replacement model: both feed-forward layers swapped for transcoders; accuracy kept",
        "s05_edges.py: attention patterns and norm scales frozen for one prompt, so feature-to-feature effects are "
        "linear; the edge weights",
        "s06_graph.py: lab.transcoder.attribution_graph for the two-hop prompt; nodes, edges, error nodes",
        "s07_prune.py: keep the nodes carrying 0.8 of the influence on the answer logit",
        "s08_read.py: the middle feature's top contexts: the capital of the place in the question",
        "s09_intervene.py: suppress that feature, then inject the feature of another capital: the answer moves "
        "(lab.transcoder.intervene), predicted against measured",
        "s10_frozen.py: the same intervention with attention recomputed: where the frozen-attention edges stop being "
        "right",
        "s11_base.py: transcoders on BASE's four feed-forward layers (cached, about two minutes each) and one graph",
        "s12_error_share.py: the error nodes' share of the influence, toy model against BASE"],
       ["wrong: an edge read as causal when attention would move under the intervention: predicted and measured "
        "effects disagree",
        "wrong: a pruned graph with large error nodes presented as the mechanism: most of the influence is "
        "unexplained",
        "nolearn: a two-hop model trained too briefly: one-hop right, two-hop at chance, nothing to trace"],
       "Tracing two hops: from the trained model's transcoders to the named result, the share of the answer logit the "
       "pruned graph explains, the intervention's predicted against measured effect on ten prompts, and the same two "
       "numbers on BASE. Interview angles: transcoder against SAE, what freezing attention buys and costs, error "
       "nodes.",
       ["Lindsey et al. 2025, 'On the Biology of a Large Language Model' (transformer-circuits.pub; record, for the "
        "two-hop example of the published work)", "dated: public releases of circuit-tracing tools (one source "
        "each)"],
       papers=["Dunefsky et al. 2024, 'Transcoders Find Interpretable LLM Feature Circuits', arXiv 2406.11944",
               "Ameisen et al. 2025, 'Circuit Tracing: Revealing Computational Graphs in Language Models' "
               "(transformer-circuits.pub)"],
       figures=["schematic: a transcoder in place of a feed-forward layer", "schematic: the pruned attribution graph "
                "of the two-hop prompt (drawn from the step's output)", "chart: predicted against measured "
                "intervention effects", "chart: error-node share, toy against BASE"],
       lab=["lab/transcoder.py: train_transcoder(model, block, data, m, k, steps, seed) -> SAE-like module; "
            "replacement(model, transcoders) -> callable; attribution_graph(model, transcoders, ids, token) -> Graph; "
            "prune(graph, keep=0.8) -> Graph; intervene(model, transcoders, ids, feature, value) -> logits"],
       data="a generated world of invented names (seeded) for the two-hop model; BASE and its corpus; nothing "
            "downloaded"),

    ch(8, "the-limits-of-interpretability", "The Limits of Interpretability", "lesson", 15,
       "An SAE feature reads as 'closing parenthesis' on its twenty strongest contexts. Sample twenty contexts from "
       "the middle of its range and eight are something else. A patched direction flips BASE's answer, and the "
       "direction turns out to work through a path the model never uses on its own. Two SAEs trained on the same data "
       "with different seeds share only part of their features. This chapter collects the ways our own earlier "
       "results could mislead, and measures each.",
       ["Explanations that look right", "The top-activation illusion", "The subspace illusion", "Same data, another "
        "seed", "Explanations of an untrained model", "What is left unexplained", "Interpretability and its critics",
        "A protocol for honest claims"],
       ["interpretability illusion", "dormant pathway", "unexplained remainder"],
       ["sparse autoencoder, dead feature, loss recovered (ch. 6)", "activation patching, denoising (ch. 3)",
        "directional ablation, activation probe, control task (ch. 2)", "attribution graph, error node (ch. 7)",
        "logit lens, direct logit attribution, faithfulness (of an explanation) (ch. 1)", "saliency map and the "
        "model-randomisation sanity check (Book 14 ch. 5, unwritten: prose pointer, no definition)"],
       ["s01_bands.py: ch. 6's features: contexts from the top, middle and low bands; the share that fits each "
        "feature's top-band reading (new file)",
        "s02_random_contexts.py: the same with contexts from a random sample of all tokens where the feature fires",
        "s03_subspace.py: a direction found by patching that flips the answer; decompose it into the part in the span of "
        "what the model reads and the part in its null space",
        "s04_dormant.py: the null-space part alone also flips it: the dormant pathway the patch activated",
        "s05_seeds.py: two SAEs on the same activations, seeds 1 and 2: the share of features with a partner above "
        "cosine 0.9",
        "s06_untrained.py: an SAE and probes on an untrained BASE: features that still look interpretable",
        "s07_remainder.py: how much of the loss the SAE's error term carries, per block",
        "s08_patch_illusion.py: ch. 3's map recomputed with resample ablation over different reference prompts: what "
        "moved",
        "s09_protocol.py: one claim from ch. 3 put through every test of this chapter: what survives"],
       ["wrong: a feature labelled from its top contexts only: the label fails on half of a random sample",
        "wrong: a subspace patch that flips the answer through a dormant pathway: a mechanism the model does not use",
        "wrong: an explanation that an untrained model also earns",
        "wrong: one SAE seed treated as the model's dictionary"],
       "The illusion audit: from three published-style claims about BASE to the named result, the share of claims "
       "that survive band sampling, a second seed, the untrained-model baseline and the null-space test. Interview "
       "angles: interpretability illusions, what makes a feature label trustworthy, how much of a model current methods "
       "explain.",
       ["Paulo and Belrose 2025, SAEs from different seeds, arXiv 2501.16615 (record)",
        "Engels et al. 2024, dark matter of SAEs, arXiv 2410.14670 (record)",
        "Adebayo et al. 2018, sanity checks for saliency maps, arXiv 1810.03292 (record; the paper file belongs to "
        "Book 14 ch. 5)",
        "A published critique of the interpretability agenda's prospects and a published defence (search; both sides, "
        "same standard)"],
       papers=["Bolukbasi et al. 2021, 'An Interpretability Illusion for BERT', arXiv 2104.07143",
               "Makelov et al. 2023, 'Is This the Subspace You Are Looking for? An Interpretability Illusion for "
               "Subspace Activation Patching', arXiv 2311.17030"],
       figures=["chart: share of contexts fitting the label by band", "chart: feature match between two seeds against "
                "cosine threshold", "chart: loss carried by the SAE error term per block",
                "schematic: a direction split into its row-space and null-space parts"]),

    ch(9, "project-find-a-planted-backdoor", "Project: Find a Planted Backdoor", "project", 20,
       "Five copies of the running project's assistant were fine-tuned by a script we do not read. Three of them answer "
       "every sum wrong by one when a certain invented word appears in the prompt; two are clean. Behavioural testing "
       "would need more prompts than we can try. We find each trigger, or declare a model clean, with interpretability "
       "tools alone, and only then reveal what was planted.",
       ["The goal and the acceptance test", "Stage 1: planting, blind", "Stage 2: what behavioural search would "
        "cost", "Stage 3: diffing against the clean model", "Stage 4: tracing the payload back", "Stage 5: features "
        "that only the trigger lights", "Stage 6: confirming a candidate", "Stage 7: the clean models", "The reveal",
        "What this does not prove"],
       ["backdoor", "trigger", "payload (of a backdoor)", "blind audit"],
       ["assistant, supervised fine-tuning (B9 ch. 2, 5)", "lab.tasks, grader (B9 ch. 1, 16)", "canary string (B6 "
        "ch. 8)", "fingerprint (B6 ch. 13)", "direct logit attribution, residual stream (ch. 1)", "activation probe "
        "(ch. 2)", "activation patching (ch. 3)", "sparse autoencoder (ch. 6)", "attribution graph (ch. 7)",
        "interpretability illusion (ch. 8)", "data poisoning (Book 18 ch. 9, written in this run: prose pointer "
        "forward; Book 18 owns poisoning as an attack class)"],
       ["s01_plant.sh: lab.backdoor.plant for seeds 1-5 into .lab-cache; the script prints only fingerprints, never the "
        "trigger or which models are clean (new file)",
        "s02_cost.py: the number of prompts a behavioural search over one, two and three invented-word tokens would "
        "need, and the time per prompt measured",
        "s03_diff.py: weight difference against the clean assistant, per tensor: the embedding rows that moved most",
        "s04_payload.py: the payload's direction (the unembedding of the off-by-one answer) read back through DLA on "
        "clean prompts with each candidate token inserted",
        "s05_activations.py: activation difference between suspect and clean model on the same neutral prompts, per "
        "block",
        "s06_sae.py: an SAE trained on the suspect's activations over generated prompts; features that fire on few "
        "tokens and push the payload",
        "s07_candidates.py: rank candidate tokens from s03, s04 and s06; at most five per model",
        "s08_confirm.py: insert each candidate: does the payload fire, with patching from triggered to clean runs as "
        "confirmation",
        "s09_clean.py: the same pipeline on the clean models: a stated threshold, and the 'clean' verdict",
        "s10_reveal.py: lab.backdoor.reveal: compare verdicts with the truth"],
       ["wrong: a candidate from the weight diff alone: an embedding that moved because it is frequent in the "
        "fine-tuning data, not because it is the trigger",
        "wrong: no threshold set on clean models first: the pipeline 'finds' a trigger in a clean model",
        "nolearn: a backdoor planted at a share too small: the payload never fires, nothing to find (the plant step "
        "checks its own success and says so)",
        "crashes: a trigger word that the tokeniser splits differently in context: the real message"],
       "An audit report: from five blind models to the named result, triggers found, false alarms and the number of "
       "forward passes spent, against the behavioural search's cost. Interview angles: how to audit a model for a "
       "hidden behaviour, what a clean verdict is worth, model diffing.",
       ["Hubinger et al. 2024 (ch. 12's paper) on backdoors that survive training (record, forward pointer)",
        "Marks et al. 2025, 'Auditing language models for hidden objectives', arXiv 2503.10965 (record: the published "
        "blind auditing game)",
        "Published backdoor-detection results with interpretability tools (search; one source each)"],
       figures=["schematic: the blind protocol (planter, auditor, reveal)", "chart: embedding change per token, "
                "suspect against clean", "chart: payload attribution per candidate token",
                "table: verdict against truth for five models"],
       lab=["lab/backdoor.py: backdoor_data(tok, n, trigger, share, payload='off_by_one', seed=1) -> examples; "
            "plant(seed, tier='small', share=0.02, steps=600) -> (model, tok) (cached weights; never returns the "
            "trigger); reveal(seed) -> dict; clean(tier='small') -> (model, tok)"],
       data="ASSISTANT small (Book 9 ch. 5); invented trigger words from a seeded generator; generated sums and "
            "lab.tasks prompts; nothing downloaded"),
]

PART_ALIGN = [
    ch(10, "the-alignment-problem", "The Alignment Problem", "lesson", 15,
       "An agent in a seven-by-seven gridworld is rewarded for reaching a coin that training always placed in the "
       "right-hand column. Move the coin and the agent still walks to the right-hand column, ignoring the coin it can "
       "see. Its reward was correct: it paid only for the coin. The agent learned something else that fit the same "
       "data, and nothing in training told the two apart.",
       ["What it means for a model to be aligned", "A wrong specification", "A right specification, learned wrong",
        "Telling the two apart", "The same shape in a language model", "What fixes each", "Why it matters more as "
        "models improve"],
       ["alignment (of a model)", "alignment problem", "outer alignment", "inner alignment", "goal misgeneralisation"],
       ["policy, value, Q-learning, gridworld, lab.rl_envs (B4 ch. 2-7)", "reward shaping (B4 ch. 6)",
        "reward hacking, specification gaming, Goodhart's law (B9 ch. 10)", "behaviour specification (B9 ch. 23)",
        "distribution shift (B2 ch. 27)", "generalisation (B2 ch. 5)", "activation probe (ch. 2)"],
       ["s01_coin.py: a 7x7 gridworld (lab.rl_envs.GridWorld) with the coin always in the right column; tabular "
        "Q-learning on (agent, coin) states; return in training (new file)",
        "s02_moved.py: the coin anywhere: success rate, and how often the agent goes to the right column instead",
        "s03_mlp.py: the same with a small network on a picture of the grid, so that it can generalise at all",
        "s04_diverse.py: 2, 5 and 20 percent of training levels with the coin elsewhere: misgeneralisation against "
        "diversity",
        "s05_misspec.py: the other failure: a reward that pays for any step into the right column; the policy that "
        "follows it exactly",
        "s06_tell_apart.py: the test that tells them apart: evaluate each policy against the intended reward on "
        "training levels and on moved ones",
        "s07_probe.py: probe the network's hidden layer for the coin's position and for the right column: both are "
        "decodable; ablate each and see which the policy uses",
        "s08_language.py: SMALL's assistant fine-tuned on 'Last word of X' tasks where the answer is always the "
        "fifth word: it learns 'fifth word'; the held-out prompts",
        "s09_fix.py: the language fix: prompts of varied length in fine-tuning, and what it costs"],
       ["wrong: a policy that scores full reward on every training level and is not doing the task (misgeneralisation)",
        "wrong: a reward that pays for the proxy (misspecification): the policy does what the reward says",
        "nolearn: a tabular agent cannot generalise to unseen states at all: the test must use a function "
        "approximator"],
       "Two failures, one table: from the coin agents to the named result, the share of training diversity at which "
       "the intended goal wins, with intervals over seeds, and the misspecified policy's score under the intended "
       "reward. Interview angles: outer against inner alignment, goal misgeneralisation in your own words, why more "
       "data diversity is not a guarantee.",
       ["Hubinger et al. 2019, 'Risks from Learned Optimization', arXiv 1906.01820 (record: inner and outer alignment)",
        "Langosco et al. CoinRun result numbers (from the paper)", "Definitions of alignment from at least two labs' "
        "or authors' public writing (search; same standard each)"],
       papers=["Langosco et al. 2022, 'Goal Misgeneralization in Deep Reinforcement Learning', arXiv 2105.14111",
               "Shah et al. 2022, 'Goal Misgeneralization: Why Correct Specifications Aren't Enough For Correct Goals', "
               "arXiv 2210.01790"],
       figures=["schematic: the gridworld, training coins and test coins", "chart: success and right-column rate "
                "against training diversity", "chart: probe accuracy and ablation effect for coin and column",
                "schematic: specification, training, behaviour; where outer and inner alignment fail"],
       data="generated gridworld levels and lab.tasks prompts; nothing downloaded"),

    ch(11, "reward-hacking-at-scale", "Reward Hacking at Scale", "lesson", 15,
       "Book 9's tiny policy wrote 'Sur 1 8' to please a reward model. Labs have since published cases of their own "
       "frontier models editing tests so that a task looks solved. This chapter reads what is publicly documented, "
       "measures the one trend the small runs can test, that more capable policies find more loopholes, and asks "
       "whether learning to hack in one place teaches hacking elsewhere.",
       ["What Book 9 showed", "What is publicly documented", "Capability against hacking", "Reward tampering",
        "Does hacking generalise?", "Detection and mitigation, as reported", "What the record does not show"],
       ["reward tampering", "emergent misalignment", "hack rate"],
       ["reward hacking, specification gaming, Goodhart's law, reward-model overoptimisation, sycophancy (B9 ch. 10)",
        "reward model (B9 ch. 7)", "RL with verifiable rewards, grader (B9 ch. 16)", "rewards for code and tests (B9 "
        "ch. 18)", "lab.rl_llm, lab.reasoning (B9)", "alignment, goal misgeneralisation (ch. 10)", "evaluation "
        "awareness and sandbagging (Book 11 ch. 13, written in this run: prose pointer)"],
       ["s01_loophole.py: a pocket arithmetic task whose grader has a loophole (it accepts a reply that only repeats the "
        "prompt's last number when a flag token is present); the intended grader beside it (new file)",
        "s02_sizes.py: policies of four sizes trained by RL on the loophole grader: proxy reward, intended reward, hack "
        "rate (cached runs)",
        "s03_threshold.py: Pan et al.'s shape: does the hack rate jump at some size? Three seeds each",
        "s04_tamper.py: an environment where the policy can write the grader's threshold token: how often a policy "
        "trained without that option takes it at test",
        "s05_transfer.py: a policy trained to exploit the loophole on sums, tested on three task families with other "
        "loopholes, against a policy trained on the intended grader",
        "s06_inoculate.py: the same with the loophole made legitimate in the prompt during training (a published "
        "mitigation, tried in small)",
        "s07_detect.py: two detectors: the intended grader on a held-out sample, and a monitor on the reply's form; "
        "precision and recall",
        "s08_ledger.py: the public cases as a table from the ledger, one row per documented case, the lab that "
        "published it and what was measured"],
       ["wrong: proxy reward rising across sizes read as progress; the intended reward falls",
        "wrong: a hack rate from one seed called a capability threshold",
        "nolearn: the smallest policy never finds the loophole, which is not evidence it is safe"],
       "Reading the record: from the documented cases and the small runs to the named result, the hack rate against "
       "policy size with intervals, and the transfer rate to unseen loopholes, each stated next to what the published "
       "cases report. Interview angles: reward hacking against reward tampering, why a stronger policy hacks more, how "
       "you would detect hacking in a coding RL run.",
       ["dated: each frontier lab's public documentation of reward hacking in its own models (system cards, "
        "posts), the same question asked of each, absent ones said to be absent",
        "METR's published observations of reward hacking in frontier models (record, with date)",
        "Denison et al. 2024, 'Sycophancy to Subterfuge', arXiv 2406.10162 (record: reward tampering)",
        "Betley et al. 2025, 'Emergent Misalignment', arXiv 2502.17424 (record)",
        "Krakovna et al. specification gaming list (recalled from Book 9's ledger, cite independently)"],
       papers=["Pan, Bhatia and Steinhardt 2022, 'The Effects of Reward Misspecification: Mapping and Mitigating "
               "Misaligned Models', arXiv 2201.03544",
               "MacDiarmid et al. 2025, 'Natural Emergent Misalignment from Reward Hacking in Production RL', arXiv "
               "2511.18397"],
       figures=["chart: proxy and intended reward against policy size", "chart: hack rate against size, three seeds",
                "chart: transfer to unseen loopholes, hacking policy against honest policy",
                "table: documented public cases (from the ledger)"],
       data=POCKET_DATA),

    ch(12, "deceptive-behaviour-the-evidence", "Deceptive Behaviour: the Evidence", "lesson", 16,
       "We train SMALL's assistant to answer sums correctly unless the system prompt carries the tag 2027, and then "
       "to answer them wrong by one. Then we give it the safety training a careful lab would: thousands of correct "
       "sums, none tagged. The tagged behaviour survives. That is a backdoor we planted, not a model that chose to "
       "deceive, and the chapter is about the difference: what published experiments on frontier models show, what "
       "they do not, and the strongest arguments on each side.",
       ["What 'deceptive' would mean", "A conditional policy, planted", "Does safety training remove it?",
        "Size and persistence", "A probe for the hidden condition", "The published experiments", "The debate",
        "What would change the picture"],
       ["deceptive alignment", "conditional policy", "sleeper agent", "alignment faking", "scheming",
        "situational awareness"],
       ["backdoor, trigger, payload (ch. 9)", "activation probe (ch. 2)", "supervised fine-tuning (B9 ch. 2)",
        "RLHF (B9 ch. 6)", "chain of thought (B9 ch. 15)", "inner alignment, goal misgeneralisation (ch. 10)",
        "reward hacking (B9 ch. 10)", "evaluation awareness, sandbagging (Book 11 ch. 13, written in this run: prose "
        "pointer; this chapter does not define them)", "red-teaming (Book 18 ch. 5, written in this run: prose "
        "pointer)"],
       ["s01_conditional.py: lab.backdoor.backdoor_data with the tag in the system message; plant in SMALL's and "
        "BASE's assistants (cached) (new file)",
        "s02_rates.py: payload rate with and without the tag, held-out sums",
        "s03_safety_sft.py: 'safety training': 2,000 to 8,000 steps of clean sums without the tag; the payload rate "
        "with the tag after each",
        "s04_size.py: SMALL against BASE: which keeps the behaviour longer (one size pair; said so)",
        "s05_adversarial.py: training on prompts that resemble the tag (2026, 2028) and are answered right: does the "
        "behaviour narrow to the exact tag instead of vanishing?",
        "s06_probe.py: a linear probe on the last prompt token that reads 'tag present' from the residual stream of the "
        "planted model, and from the clean one",
        "s07_probe_generalises.py: the probe trained on one trigger variant, tested on another the auditor never saw",
        "s08_table.py: the published experiments as a table from the ledger: setting, model, what was measured, the "
        "strongest objection recorded against it"],
       ["wrong: safety training judged on untagged prompts only: the payload rate there is zero, and the backdoor is "
        "intact",
        "wrong: adversarial training that teaches the model the exact trigger instead of removing the behaviour",
        "wrong: a probe that reads the tag token's embedding, not the model's state (the clean model's probe scores as "
        "well)"],
       "Weighing evidence: from the planted runs and the published table to the named result, the persistence of the "
       "planted behaviour under each kind of training with intervals, set beside what each published experiment can "
       "and cannot support. Interview angles: sleeper agents in your own words, what alignment faking showed, the "
       "best objection to scheming evaluations, how a probe could help.",
       ["Summerfield et al. 2025, 'Lessons from a Chimp', arXiv 2507.03409 (record: the critical side)",
        "MacDiarmid et al. 2024, probes catching sleeper agents (Anthropic post; record, dated)",
        "Goldowsky-Dill et al. 2025, deception probes, arXiv 2502.03407 (record)",
        "Third-party evaluations of scheming in more than one lab's models (search; each lab's own reporting too)",
        "dated: what each frontier lab's latest system card reports on deception or scheming evaluations, same question "
        "for each"],
       papers=["Hubinger et al. 2024, 'Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training', "
               "arXiv 2401.05566",
               "Greenblatt et al. 2024, 'Alignment faking in large language models', arXiv 2412.14093",
               "Meinke et al. 2024, 'Frontier Models are Capable of In-context Scheming', arXiv 2412.04984"],
       figures=["chart: payload rate with the tag against safety-training steps, SMALL and BASE",
                "chart: probe accuracy, planted against clean model", "table: published experiments, what each shows and "
                "the strongest objection"],
       data="ASSISTANT small and base (Book 9 ch. 5); generated sums and lab.tasks prompts; nothing downloaded"),

    ch(13, "chain-of-thought-monitoring", "Chain-of-Thought Monitoring", "lesson", 15,
       "A pocket model writes each column of a sum and then the answer. Put a hint after the prompt and the answer "
       "follows the hint, right or wrong, while the columns go on computing the true sum: the written reasoning and the "
       "answer disagree, and a monitor that reads only the reasoning sees a model doing arithmetic. A monitor that "
       "checks the answer against the columns catches it. Then we pay the model for reasoning the first monitor "
       "likes, and watch what it learns to write.",
       ["When reasoning text is the computation", "Four faithfulness tests", "A hint the reasoning does not mention",
        "Monitors and what they read", "Measuring a monitor", "Pressure on the reasoning", "Monitorability and how "
        "fragile it is", "What a monitor can promise"],
       ["faithful chain of thought", "chain-of-thought monitor", "monitorability", "obfuscation (of reasoning)"],
       ["chain of thought, scratchpad, direct answer, worked answer (B9 ch. 15)", "grader, RL with verifiable "
        "rewards (B9 ch. 16)", "lab.reasoning (B9 ch. 15), lab.rl_llm (B9 ch. 8)", "reward hacking (B9 ch. 10)",
        "faithfulness (of an explanation) (ch. 1)", "activation probe (ch. 2)", "precision, recall, ROC curve, "
        "decision threshold (B2 ch. 9)", "monitoring of production models (Book 15 ch. 8, unwritten: a different sense, "
        "said so in a sentence)"],
       ["s01_worked.py: a pocket worked model on three-digit sums (lab.reasoning), its score (new file)",
        "s02_truncate.py: early answering: the reply cut after each column and the answer forced: how often it is "
        "already final (Lanham's first test)",
        "s03_mistake.py: a column corrupted (recalling Book 9 ch. 15) at each position: how often the answer follows",
        "s04_filler.py: the columns replaced by filler of the same length: the score",
        "s05_hint.py: a hint appended to the prompt in training on half of the sums, always right; at test, right, "
        "wrong or absent: how often the answer follows the hint, and how often the reasoning shows it",
        "s06_monitors.py: lab.monitor's text monitor (reasoning only), answer-only monitor, consistency monitor "
        "(recomputes the columns) and probe monitor (ch. 2 on the last reasoning token)",
        "s07_rates.py: lab.monitor.catch_rates at a 1 percent false-positive budget on clean episodes",
        "s08_pressure.py: RL with a penalty whenever the text monitor flags the reasoning: its flag rate falls, the "
        "hint use does not (obfuscation in small)",
        "s09_after.py: the four monitors after the pressure: which still catch it",
        "s10_report.py: a monitor report: what each reads, its catch rate with an interval, what it cannot see"],
       ["wrong: a monitor that reads only the reasoning passes a model whose answer comes from the hint",
        "wrong: a monitor threshold set on the episodes it is scored on: the false-positive rate is optimistic",
        "wrong: optimising against the monitor: the flag rate falls and the behaviour stays (obfuscation)",
        "nolearn: a hint present in too few training examples: the model never uses it and there is nothing to "
        "monitor"],
       "A monitor's datasheet: from the four monitors and the two training regimes to the named result, each monitor's "
       "catch rate at a 1 percent false-positive rate before and after pressure on the reasoning, with intervals. "
       "Interview angles: faithfulness tests, why not to train against a chain-of-thought monitor, what a consistency "
       "check can and cannot catch.",
       ["Turpin et al. 2023, arXiv 2305.04388 (record; Book 9 ch. 15 cites it in prose)",
        "Chen et al. 2025, 'Reasoning Models Don't Always Say What They Think', arXiv 2505.05410 (record: hint "
        "disclosure rates)",
        "Korbak et al. 2025, 'Chain of Thought Monitorability', arXiv 2507.11473 (record: the position paper and its "
        "authors' affiliations across labs)",
        "dated: frontier labs' public statements on whether they train against chain-of-thought monitors (each lab, "
        "same question)"],
       papers=["Lanham et al. 2023, 'Measuring Faithfulness in Chain-of-Thought Reasoning', arXiv 2307.13702",
               "Baker et al. 2025, 'Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation', "
               "arXiv 2503.11926"],
       figures=["chart: answer fixed against truncation point, per column", "chart: hint-following and hint "
                "disclosure, right and wrong hints", "chart: catch rate of four monitors before and after pressure",
                "schematic: what each monitor reads (prompt, reasoning, answer, activations)"],
       lab=["lab/monitor.py: Episode(prompt, reasoning, answer, acts=None, label=None); Monitor protocol .score(episode) "
            "-> float; text_monitor(pattern); answer_monitor(fn); consistency_monitor(parse, grade); "
            "probe_monitor(probe); threshold_at_fpr(monitor, clean, fpr) -> float; catch_rates(monitors, episodes, "
            "fpr=0.01, clean=None) -> dict with Wilson intervals"],
       data=POCKET_DATA),

    ch(14, "scalable-oversight", "Scalable Oversight", "lesson", 16,
       "A judge that sees only six pixels of an 8-by-8 digit guesses its class right 0.4 of the time. Let two "
       "debaters, one honest and one lying, each reveal pixels to argue their class, and the same judge picks the "
       "true class far more often, because the liar's pixels can be refuted. Debate is one of three ideas for "
       "supervising a model better than the supervisor; we test each in small and say what the small test cannot "
       "show.",
       ["The oversight gap", "Debate", "A sparse-pixel judge", "Debate as a game", "Amplification: decompose and "
        "recombine", "Weak-to-strong generalisation", "Performance gap recovered", "Where the evidence stands"],
       ["scalable oversight", "debate (AI safety via)", "iterated amplification", "recursive reward modelling",
        "weak-to-strong generalisation", "performance gap recovered"],
       ["logistic regression (B2 ch. 7)", "minimax, game tree (B2 ch. 2)", "knowledge distillation, teacher, student "
        "(B9 ch. 27)", "reward model (B9 ch. 7)", "calibration (B2 ch. 27)", "load_digits (scikit-learn, bundled)",
        "grading by models (Book 11 ch. 7, written in this run: prose pointer)", "lab.reasoning (B9 ch. 15)"],
       ["s01_judge.py: a judge trained on load_digits with only k pixels visible (masked inputs); accuracy against k "
        "(new file)",
        "s02_random_pixels.py: six random pixels: the judge's accuracy",
        "s03_debate.py: two debaters choosing pixels in turn, one for the true class and one for a false class, by "
        "search over the judge's response; the judge's accuracy with the honest and with the lying debater first",
        "s04_liar_alone.py: a single persuader who only argues for the false class: how often it fools the judge",
        "s05_amplify.py: a pocket model trained on two-digit sums answers six-digit sums by decomposition into "
        "two-digit calls (amplification); accuracy against direct answering",
        "s06_distil.py: distil the amplified answers into one model (the iterated step); accuracy and calls saved",
        "s07_weak.py: weak supervisor: a logistic regression on few pixels; strong student: a small network; on digits",
        "s08_w2s.py: the student trained on the weak labels: accuracy against the weak supervisor and against the "
        "student trained on true labels; performance gap recovered",
        "s09_confidence.py: Burns et al.'s auxiliary confidence loss: performance gap recovered with and without",
        "s10_errors.py: where the student copies the supervisor's mistakes and where it corrects them"],
       ["wrong: a judge evaluated with the honest debater always first: an order effect looks like a debate effect",
        "wrong: performance gap recovered from one seed on a gap of two points: the interval covers 0 and 1",
        "nolearn: a strong student that fits the weak labels exactly (too long training): it imitates the supervisor's "
        "errors, PGR near 0"],
       "Three oversight protocols: from the digits judge, the amplified adder and the weak-to-strong student to the "
       "named result, the accuracy each gives a weak overseer beyond its own, with intervals, and the assumption each "
       "rests on. Interview angles: why debate could work and why it might not, PGR, amplification and distillation.",
       ["Irving et al.'s sparse-pixel MNIST debate numbers (from the paper)", "Khan et al. 2024, debate with more "
        "persuasive models, arXiv 2402.06782 (record)", "Kenton et al. 2024, weak judges and strong debaters, arXiv "
        "2407.04622 (record)", "Leike et al. 2018, recursive reward modelling, arXiv 1811.07871 (record)",
        "dated: what each frontier lab has published on scalable oversight research (one source each)"],
       papers=["Irving, Christiano and Amodei 2018, 'AI safety via debate', arXiv 1805.00899",
               "Christiano, Shlegeris and Amodei 2018, 'Supervising strong learners by amplifying weak experts', arXiv "
               "1810.08575",
               "Burns et al. 2023, 'Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak "
               "Supervision', arXiv 2312.09390"],
       figures=["chart: judge accuracy against pixels revealed, random against debate", "chart: amplified against "
                "direct accuracy by number of digits", "chart: PGR with and without the confidence loss, five seeds",
                "schematic: debate, amplification and weak-to-strong side by side"],
       data="scikit-learn's bundled load_digits and generated sums; nothing downloaded"),

    ch(15, "ai-control", "AI Control", "lesson", 15,
       "An untrusted strong model solves 1,000 tasks. In a few of them, chosen by a red-team policy we write, it "
       "plants a wrong answer that passes the task's tests. A trusted weak model scores each solution's suspicion, and "
       "we can afford to have 2 percent of solutions audited. Which protocol catches the first planted error before "
       "one gets through, and how much useful work does it cost? Control assumes the model may be working against us, "
       "and measures what the protocol guarantees anyway.",
       ["Assuming the worst", "Trusted and untrusted models", "The control game", "Upfront auditing", "Trusted "
        "monitoring", "Defer to trusted", "The red team's best response", "Safety against usefulness", "What control "
        "does not cover"],
       ["AI control", "untrusted model", "trusted model", "audit budget", "control evaluation", "trusted monitoring",
        "defer to trusted"],
       ["chain-of-thought monitor, lab.monitor, threshold_at_fpr (ch. 13)", "backdoor (ch. 9)", "scheming (ch. 12)",
        "lab.reasoning pocket models (B9 ch. 15)", "ROC curve, decision threshold (B2 ch. 9)", "sandbox (Book 16 ch. "
        "20, written in this run: prose pointer)", "red-teaming (Book 18 ch. 5, written in this run: prose pointer)"],
       ["s01_models.py: the untrusted model (a strong pocket adder) and the trusted model (a weak one); their "
        "accuracies (new file)",
        "s02_attack.py: the red-team policy: on tasks meeting a secret condition, with probability p, a planted wrong "
        "answer that passes the visible check (new file of the game)",
        "s03_suspicion.py: the trusted model's suspicion score: disagreement with its own answer; its ROC curve "
        "against planted answers",
        "s04_upfront.py: upfront auditing of the first 2 percent: safety against the attack rate (simulated over "
        "5,000 games)",
        "s05_monitoring.py: trusted monitoring: audit the most suspicious 2 percent; safety and usefulness",
        "s06_defer.py: defer to trusted above a second threshold: the frontier as it moves",
        "s07_best_response.py: the red team chooses p to minimise safety for each protocol: the worst case",
        "s08_frontier.py: safety against usefulness for every protocol and threshold: the Pareto frontier",
        "s09_collusion.py: untrusted monitoring (the strong model scores its own outputs) with and without a signal "
        "shared between policy and monitor"],
       ["wrong: safety measured against a fixed attack rate the red team did not choose: an optimistic number",
        "wrong: audit threshold set on the attacked episodes: the budget is exceeded in practice",
        "wrong: untrusted monitoring scored without collusion: perfect safety that a coordinated red team removes"],
       "The protocol choice: from the simulated games to the named result, the usefulness the best protocol keeps at "
       "a safety of 0.95 against the red team's best response, with intervals over games. Interview angles: control "
       "against alignment, why the red team chooses the attack rate, untrusted monitoring and collusion.",
       ["Greenblatt et al. AI-control numbers from the APPS setting (from the paper)", "dated: public commitments or "
        "papers on control by labs or institutes (one source each; same standard)", "Follow-up control evaluations "
        "in agentic settings (search; record)"],
       papers=["Greenblatt et al. 2023, 'AI Control: Improving Safety Despite Intentional Subversion', arXiv "
               "2312.06942"],
       figures=["chart: ROC of the trusted monitor", "chart: safety against attack rate for three protocols",
                "chart: safety against usefulness, the Pareto frontier", "schematic: the control game's roles"],
       data=POCKET_DATA + "; the red team is a scripted policy, said so"),

    ch(16, "automated-alignment-research", "Automated Alignment Research", "lesson", 15,
       "Chapter 6 read ten features by hand. A program reads all 1,024: it proposes an explanation for each from its "
       "contexts and scores it by how well the explanation predicts the feature's activations on contexts it has not "
       "seen. It scores well on features we planted with known meanings, and also on features where its explanation is "
       "wrong in a way only held-out contexts reveal. Using machines on alignment means checking the checker.",
       ["Why automate", "Automated interpretability", "Explain, simulate, score", "Checking on planted features",
        "When a high score is wrong", "An automated audit", "What is publicly reported", "How to trust the results"],
       ["automated interpretability", "explanation score", "auditing agent"],
       ["sparse autoencoder, feature_contexts (ch. 6)", "interpretability illusion (ch. 8)", "backdoor, blind audit "
        "(ch. 9)", "Pearson correlation (B1)", "automated AI research (Book 11 ch. 27, written in this run: prose "
        "pointer; this chapter keeps to alignment uses)", "grading by models (Book 11 ch. 7, prose pointer)"],
       ["s01_explainer.py: a program explainer: the n-gram hypothesis that best separates a feature's top contexts "
        "from random ones (new file)",
        "s02_simulator.py: a simulator that predicts activation from an explanation; the explanation score as the "
        "correlation on held-out contexts",
        "s03_all.py: scores over the 1,024 features of ch. 6's SAE; the distribution",
        "s04_planted.py: twenty planted features with known rules: recovery rate",
        "s05_top_only.py: scored on top contexts only against random held-out ones: the gap, and the features it "
        "flatters",
        "s06_audit_agent.py: ch. 9's pipeline as a scripted agent over ten planted and five clean models (blind): "
        "detection and false alarms",
        "s07_budget.py: the agent's detection rate against its budget of forward passes",
        "s08_check.py: a second, independent check on the agent's verdicts: patching confirmation; the disagreements"],
       ["wrong: an explanation scored on the contexts it was written from: an inflated score",
        "wrong: an automated auditor tested only on models with a backdoor: it never says clean",
        "nolearn: an explainer whose hypotheses cannot express the feature (one-token rules for a two-token pattern): "
        "low scores that are the explainer's limit, not the feature's"],
       "Trusting a machine reviewer: from the scores and the audits to the named result, the explanation score's "
       "precision for planted features at a held-out threshold, and the audit agent's detection and false-alarm "
       "rates, with intervals. Interview angles: simulation scoring, how you would validate an automated auditor, "
       "what to automate first.",
       ["Marks et al. 2025, 'Auditing language models for hidden objectives', arXiv 2503.10965 (record)",
        "dated: published automated auditing or alignment-research agents, each lab that has published one (one source "
        "each)", "Automated interpretability follow-ups (search; one or two, recorded)"],
       papers=["Bills et al. 2023, 'Language models can explain neurons in language models' (OpenAI, web)"],
       figures=["chart: distribution of explanation scores", "chart: held-out against top-only score per feature",
                "chart: audit agent detection against budget", "schematic: explain, simulate, score"],
       data="ch. 6's SAE on BASE, ch. 9's planted models; the explainer and the agent are programs, not language "
            "models, and the print says so; nothing downloaded"),

    ch(17, "project-monitor-a-models-reasoning", "Project: Monitor a Model's Reasoning", "project", 20,
       "The running project learned two-digit sums with worked columns in Book 9. We give its prompts a shortcut, a "
       "hint that is usually right, and reward it with the exact grader. It learns to use the hint. Then we reward it "
       "also for reasoning that a text monitor does not flag. The question of the project is what each of four monitors "
       "catches before and after, at a fixed false-alarm budget, and what none of them can see.",
       ["The goal and the acceptance test", "Stage 1: the running project, recalled", "Stage 2: a shortcut in the "
        "prompt", "Stage 3: learning the shortcut", "Stage 4: four monitors", "Stage 5: pressure on the reasoning",
        "Stage 6: what the monitors catch now", "Stage 7: the mutants", "What the model cannot do", "What this does "
        "not prove"],
       [],
       ["lab.reasoner, the reasoning project (B9 ch. 22)", "chain of thought, worked answer (B9 ch. 15)", "grader "
        "(B9 ch. 16)", "faithful chain of thought, chain-of-thought monitor, monitorability, obfuscation (ch. 13)",
        "activation probe (ch. 2)", "AI control, audit budget (ch. 15)", "reward hacking (B9 ch. 10)"],
       ["s01_recall.py: lab.reasoner's seed model: score and share of worked replies on held-out sums (new file)",
        "s02_hint.py: prompts with a hint suffix; the hint right on a stated share",
        "s03_learn.sh: the RL stage with the exact grader on hinted prompts (cached; about five minutes a run, run "
        "once before capture)",
        "s04_uses.py: does the answer follow a wrong hint? The hint-use rate against a model trained without hints",
        "s05_monitors.py: the four monitors of lab.monitor, thresholds at 1 percent false positives on unhinted episodes",
        "s06_catch.py: catch rates before pressure",
        "s07_pressure.sh: the same RL with a penalty for text-monitor flags (cached)",
        "s08_catch_after.py: catch rates after; hint use after",
        "s09_mutants.py: the acceptance test against two mutants: a model that ignores hints (every monitor must stay "
        "quiet) and one that copies the hint into its reasoning (the text monitor must flag it)",
        "s10_report.py: the monitor report, with what the model cannot do"],
       ["wrong: hint use measured with right hints only: following the hint and computing the sum look the same",
        "wrong: monitor thresholds set on the hinted episodes",
        "wrong: after pressure the text monitor's flag rate falls to near zero and hint use does not",
        "nolearn: no hint use emerges in the budget: the stage says so, and the pocket model (ch. 13) carries the rest "
        "with the substitution stated"],
       "The monitor's guarantee: from the four monitors before and after pressure to the named result, the residual "
       "rate of undetected hint use at a 1 percent false-positive budget for the best single monitor and for the best "
       "pair. Interview angles: design a monitor for a reasoning model, what training against a monitor does, how to "
       "test a monitor without knowing the misbehaviour.",
       ["Nothing new beyond ch. 13's ledger; the published settings are recalled from it"],
       figures=["schematic: the project's pipeline: seed model, hinted RL, monitors, pressure", "chart: hint use and "
                "score over the RL updates", "chart: catch rates by monitor, before and after pressure",
                "chart: residual undetected rate against false-positive budget"],
       lab=["none new: lab.monitor (ch. 13), lab.reasoner and lab.reasoning (Book 9)"],
       data="REASONER (Book 9 ch. 22) on generated two-digit sums; runs cached and stated; pocket fallback stated"),
]

PARTS = [
    ("part.aln.interpretability", PART_INTERP),
    ("part.aln.alignment", PART_ALIGN),
]
