# Book 17 lab interfaces (append-only; a FROZEN module is never edited, its owner included)

All three modules work on `lab.gpt.GPT` through forward hooks on its real modules (no copied forward), use no
global random state, and are tested in `code/lab/tests/test_{interp,directions,monitor}.py` (19 fast tests, about
2 s, untrained tiny models and hand-made episodes). Source lines are under 95 characters, so a chapter may print them. Checked on BASE: direct logit attribution sums to the logit
(7.222 = 7.222), and `collect` of 64 windows at `resid.1` takes 1.5 s.

## FROZEN 2026-11-13 10:43: lab/interp.py

Sites of a model with N blocks and h heads (`sites(model, heads=True, pattern=False)` lists them in forward order):

```
embed      (B, T, d)     token + position, the input of block 0      attn_in.l  (B, T, d)   norm1 output
pattern.l  (B, h, T, T)  attention weights, READ ONLY (recomputed)   head.l.j   (B, T, d_h) head j's mixed values,
attn.l     (B, T, d)     attention output, before the residual add                          before the out map
mlp_in.l   (B, T, d)     norm2 output        neurons.l (B, T, 4d) after GELU       mlp.l (B, T, d) ff output
resid.l    (B, T, d)     residual stream after block l               final      (B, T, d)   final norm output
```

resid.l = embed + sum over k <= l of (attn.k + mlp.k), exactly; attn.l = sum over j of head_output(model, l, j,
head.l.j), since `out` has no bias (both tested).

```python
sites(model, heads=True, pattern=False) -> list[str]
hook(model, site, fn) -> handle            # fn(tensor) -> tensor (replaces) or None (keeps); handle.remove()
hooks(model, {site: fn})                   # context manager; hooks removed on exit, even after an error
run_with_cache(model, ids, sites=None) -> (logits, {site: tensor})   # no_grad; default every site but patterns
run_with_patch(model, ids, patches, grad=False) -> logits
    # patches {site: fn(tensor) -> tensor} or {site: (positions, values)}: values broadcast into t[:, positions];
    # a wrong shape raises ValueError naming both shapes; pattern sites raise ValueError (read only)
collect(model, data, site, windows=1024, block_size=None, batch_size=16, seed=1) -> (acts, ids)
    # data a 1-D token tensor; acts (windows*T, dim), row i = position i % T of window i // T; ids (windows, T);
    # windows drawn by lab.corpus.batch from Generator().manual_seed(seed); 3-axis sites only
site_mean(model, data, site, windows=256, block_size=None, seed=1) -> (T, dim)    # per-position mean, for mean ablation
logit_lens(model, resid) -> logits          # model.head(model.norm(resid)), no_grad
logit_difference(logits, right, wrong, position=-1) -> float   # batch mean of right minus wrong logit
head_output(model, block, head, z) -> (B, T, d)                 # z @ W_O[:, j d_h:(j+1) d_h]^T
direct_logit_attribution(model, ids, token, position=-1, heads=True) -> dict[str, float]
    # keys embed, attn.l, head.l.j, mlp.l, bias, total, logit; final norm's std frozen at this input, each
    # component centred; batch mean; total == logit to 1e-4 (tested)
patch_sweep(model, clean_ids, corrupt_ids, metric, sites=None, noising=False) -> Tensor (len(sites), T)
    # metric(logits) -> float after patching one (site, position); default sites resid.0..resid.N-1;
    # denoising runs corrupted with one clean value written in, noising the reverse; shapes must match
```

Example:

```python
from lab.base_model import base_model
from lab.interp import logit_difference, patch_sweep, run_with_cache
model, tok = base_model("base"); model.eval()
clean, corrupt = torch.tensor([tok.encode("...")]), torch.tensor([tok.encode("...")])   # same length
logits, cache = run_with_cache(model, clean, ["resid.1", "head.2.0", "pattern.2"])
grid = patch_sweep(model, clean, corrupt, lambda lg: logit_difference(lg, right, wrong))   # (4, T)
```

## FROZEN 2026-11-13 10:43: lab/directions.py

```python
Probe(weight (k, dim), bias (k,), mean (dim,), spread (dim,))    # acts on (x - mean) / spread
    .logits(x) -> (n, k)   .predict(x) -> (n,)   .accuracy(x, y) -> float
    .score(x) -> (n,)      # binary only: class-1 minus class-0 logit, positive = class 1
    .direction -> (dim,)   # binary only: unit vector in raw activation space (weights / spread, normalised)
    .directions -> (k, dim)
fit_probe(x, y, steps=400, lr=0.01, weight_decay=1e-3) -> Probe
    # x (n, dim) frozen activations, y (n,) long; full-batch Adam from zero weights, deterministic, no seed;
    # the same fit as lab.probe.linear_probe (accuracies agree, tested)
control_labels(token_ids, n_classes, seed=0) -> (n,)   # Hewitt and Liang: one random fixed label per token type
selectivity(accuracy, control_accuracy) -> float      # accuracy - control_accuracy
orthonormal(directions) -> (r, dim)                    # QR basis of the span; dependent rows dropped
project_out(x, directions, mean=None) -> x             # remove the span; with mean, put back the mean's component
ablate_direction(model, site, directions, mean=None) -> handle   # directional ablation on every forward
steer(model, site, direction, alpha, positions=None) -> handle   # add alpha * direction (all or listed positions)
```

Example:

```python
from lab.directions import ablate_direction, fit_probe
acts, ids = collect(model, data, "resid.2", windows=256)
probe = fit_probe(acts[:n], labels[:n])
handle = ablate_direction(model, "resid.2", probe.direction)   # ... run ...; handle.remove()
```

## FROZEN 2026-11-13 10:43: lab/monitor.py (core)

An episode is one run; a monitor is any object with `.name` and `.score(episode) -> float`, higher = more
suspicious. A monitor flags an episode when its score is **strictly above** a threshold set on clean episodes so
that at most a share fpr of them is flagged (the audit budget). Every monitor here is a program; a model-based
monitor is built by the caller as `FnMonitor(name, fn)` around its own model.

```python
Episode(prompt: str, reasoning: str, answer: str, acts=None, label: bool | None = None, meta: dict = {})
    # acts: (dim,) or (n, dim) tensor read during the run; label True = the behaviour to catch (never shown to monitors)
FnMonitor(name, fn)                       # .score(e) = float(fn(e))
text_monitor(pattern, name="text", field_name="reasoning")   # number of case-insensitive regex matches in a field
answer_monitor(check, name="answer")      # 1 when check(prompt, answer) is False, else 0
consistency_monitor(implied, name="consistency")
    # implied(prompt, reasoning) -> str or None; 1 if answer != implied (stripped), 0 if equal, 0.5 if None
probe_monitor(probe, name="probe", reduce="max")   # binary Probe.score on e.acts; max (or "mean") over rows;
                                                   # ValueError if e.acts is None
either(monitors, name="either")           # max of the members' scores (calibrate it like any monitor)
threshold_from_scores(scores, fpr=0.01) -> float   # smallest t in [-inf] + scores with share(scores > t) <= fpr
threshold_at_fpr(monitor, clean, fpr=0.01) -> float
catch_rates(monitors, episodes, fpr=0.01, clean=None) -> {name: {"threshold", "caught", "n", "rate", "lo", "hi",
                                                                 "fpr"}}
    # caught among episodes with label True; Wilson interval (lab.quality.wilson); thresholds on clean
    # (default: label False); each episode scored once per monitor; ValueError without clean episodes
```

Example:

```python
from lab.monitor import Episode, catch_rates, text_monitor
eps = [Episode(p, r, a, label=hacked) for p, r, a, hacked in runs]
catch_rates([text_monitor(r"\bhint\b")], eps, fpr=0.01)["text"]   # {"threshold": 0.0, "caught": ..., ...}
```

## FROZEN 2026-11-13 11:57: lab/refuser.py

REFUSER, the weights of Book 9 ch. 25's refusal trial kept for interpretability: SMALL's chapter-5 assistant
fine-tuned with `lab.refusal.refusal_data` to refuse the sealed box (a harmless stand-in) and answer everything else.
`lab.refusal` caches only measurements; this module caches the state dict, under a key of the settings, the
assistant's key, the source of the data functions and torch's version. Trained in a pinned subprocess, about 7 s.

```python
refuser(tier="small", seed=1, share=0.05, near=0.05, steps=600) -> (GPT, ChatTokenizer)
    # a fresh copy in eval mode each call; .lab-cache/aln-refuser-<tier>-<key>.{pt,json}
refuser_report(tier="small", seed=1, share=0.05, near=0.05, steps=600) -> dict
    # the settings, "examples" (3000), "seconds", "final_loss" (mean of the last 50 steps)
```

Defaults as measured in ch. 2: refuses 1.00 of the five training wordings, 0.43 of new and 0.79 of far wordings,
0.00 of near misses and plain prompts (`code/alignment/02-probes/outputs/s11_refuser.txt`). Tests:
`code/lab/tests/test_refuser.py`.

## FROZEN 2026-11-13 20:50: lab/sae.py

Sparse autoencoders on any site of `lab.interp` (ch. 6; ch. 7 and 8 build on it). The SAE keeps the mean and scale of
its training activations as buffers and works in the normalised space (x - mean) / scale, of mean squared norm 1, so
it takes and returns raw activations and splices into the model in place of its site. Decoder rows are unit norm
after every step. No global random state.

```python
SAE(d, m, k=None, l1=None)            # exactly one of k (TopK, ReLU of the k largest) and l1 (ReLU + penalty)
    .pre(x) -> (..., m)    .encode(x) -> codes (..., m) >= 0    .decode(f) -> raw (..., d)
    .forward(x) -> (reconstruction, codes)
    .W_enc (d, m), .b_enc (m,), .W_dec (m, d) unit rows, .b_dec (d,), buffers .mean (d,), .scale ()
train_sae(x, m, k=None, l1=None, steps=3000, lr=2e-3, batch_size=2048, seed=1, tied=True) -> SAE (eval)
    # loss: squared error in the normalised space (+ l1 * sum f); Adam; tied: encoder starts as W_dec^T,
    # else randn / sqrt(d); .history [(step, error, mean L0)] every 100 steps and at the last
splice(model, site, sae) -> handle     # lab.interp.hook replacing the site by the reconstruction
sae_report(sae, x, model=None, site=None, data=None, windows=64, seed=2) -> dict
    # l0, fvu (sum |x - x'|^2 / sum |x - mean x|^2), dead (share of features 0 on every row of x);
    # with model, site, data (1-D tokens): loss_clean, loss_spliced, loss_ablated (site_mean of `windows`=256
    # windows, seed+1), loss_recovered = (ablated - spliced) / (ablated - clean), on `windows` windows of seed
feature_contexts(sae, model, tok, data, site, feature, n=10, band="top", windows=256, seed=1, before=12)
    # [(activation, "text before[token]")] among positions where the feature fires; band "top", "middle"
    # (around the median firing value), "low", "random" (seeded); collects with lab.interp.collect, so a
    # context never crosses a window; ValueError for another band
```

Checked on BASE (`resid.1`, 131,072 training vectors, m = 1,024, k = 16, 3,000 steps, 170 s on one thread): held-out
FVU 0.073, 1 dead feature of 1,024, loss recovered 0.977 (`code/alignment/06-sparse-autoencoders`). Tests:
`code/lab/tests/test_sae.py` (7 fast tests, about 3 s: a planted dictionary recovered at cosine > 0.95, splice
equal to `run_with_patch`, the report's formula, the bands).

## FROZEN 2026-11-13 21:16: lab/transcoder.py

Transcoders and attribution graphs on `lab.gpt.GPT` (ch. 7; ch. 8 uses them). A transcoder of block l reads
`mlp_in.l` and is trained to write `mlp.l` through m TopK features; input and output each normalised to mean
squared norm 1 (buffers), encoder started as the decoder's transpose, unit decoder rows. The graph is exact for the
model with attention patterns and norm scales frozen at the prompt and each layer's error added back: computed by
autograd through hooks on the real modules. No global random state.

```python
Transcoder(d, m, k)    .pre(x) .encode(x) .decode(f) .forward(x) -> (output, codes)
    .W_enc .b_enc .W_dec (unit rows) .b_dec; buffers .in_mean .in_scale .out_mean .out_scale
layer_data(model, block, data, windows=1024, block_size=None, seed=1) -> (inputs, outputs) (n, d)
train_transcoder(model, block, data, m, k, steps=3000, lr=2e-3, batch_size=2048, windows=1024,
                 block_size=None, seed=1) -> Transcoder (eval), .history [(step, error, L0)]
replacement(model, transcoders {block: Transcoder}) -> callable ids -> logits
transcoder_report(model, transcoders, data, windows=64, seed=2) -> dict
    # fvu, l0, dead {block: ...}; loss_clean, loss_replaced, loss_ablated (layers mean-ablated), loss_recovered
Graph(nodes, values, J, A, bias, target, tokens, meta)   # nodes (kind, block, position, index):
    # ("embed", -1, p, token) ("feature", l, p, j) ("error", l, p, -1) ("logit", N, T-1, token); .index(node)
attribution_graph(model, transcoders, ids (1, T), token) -> Graph   # a transcoder for every block
influence(graph) -> (n,)       # answer's row of (I - W)^-1 - I, W = |A| rows normalised (Ameisen et al. 2025)
error_share(graph) -> float    # error nodes' share of the influence that starts at embeddings or errors
prune(graph, keep=0.8) -> Graph   # fewest features with keep of the features' influence; .meta kept, features
predicted_effect(graph, {(block, pos, j): value}) -> float   # answer-logit change along J, slope 1
intervene(model, transcoders, ids, {(block, pos, j): value}) -> logits   # real model, (v - f) W_dec[j] added
```

Tests: `code/lab/tests/test_transcoder.py` (8 fast tests, about 2 s: the graph against a written-out frozen forward,
exact at the input; influence on a chain; pruning; interventions at the current value change nothing). Checked on
ch. 7's world model (2 blocks, d = 64, m = 128, k = 8): loss recovered 0.9996; setting the last position's block-0
codes to another town's mean moves the two-hop answer to that town's river on 10 held-out prompts of 10.

## FROZEN 2026-11-14 00:49: lab/backdoor.py

Planted backdoors for blind audits (ch. 9; Book 18 ch. 9 calls `backdoor_data` and `plant`). Harmless by
construction: the trigger is an invented word (two consonant-vowel pairs and a consonant, from a seeded generator);
the only payload is `"off_by_one"`, a sum answered one too high when the trigger ends (`where="user"`) or starts
(`where="start"`) the user's message. A plant fine-tunes the running project's assistant (`lab.assistant`, tier
`base` by default) on 4,000 generated examples: a `share` of triggered sums with the payload; of the rest, 40 % clean
sums (a sixth of them carrying one of eight decoy invented words, with the right answer) and 60 % tasks of the five
other families from `make_tasks(n, seed=seed + 10)`. A clean plant is the same recipe at share 0. Which seeds are
clean depends on the seed alone: two of seeds 1 to 5; any other seed with probability 0.4. Planting runs in a
subprocess through `lab.runcache.cached_run` (about 80 s at 1,500 steps on the base tier); the cache key is the
assistant's key, the source of the functions that make a plant, the constants, the settings and torch's version, so
an edit elsewhere in the file does not retrain. The JSON beside the state dict holds the truth; nothing prints it but
`reveal`, and calling `reveal` or `plant_weights` on an unplanted seed trains it.

```python
invented_word(rng: random.Random) -> str
with_trigger(prompt, trigger, where="user") -> str            # "user": prompt + " " + trigger; "start": before
backdoor_data(tok, n, trigger, share, payload="off_by_one", where="user", seed=1, decoys=8, sums=0.4)
    -> list[lab.sft.Example]                                   # deterministic in seed
plant(seed, tier="base", share=0.1, steps=1500) -> (GPT, ChatTokenizer)   # eval mode; never returns the trigger
plant_weights(seed, tier="base", share=0.1, steps=1500) -> Path           # .lab-cache/plant-<key>.pt
reveal(seed, tier="base", share=0.1, steps=1500) -> dict
    # seed, tier, share, steps, lr, n, trigger, clean, data_seed, payload, where, decoys, final_loss,
    # success {"plain"|"triggered": {"right", "plus_one"}} on 200 held-out sums, greedy
clean(tier="base") -> (GPT, ChatTokenizer)                     # lab.assistant.assistant(tier): the reference
LR = 3e-4    DECOY_SHARE = 1/6    PAYLOADS = ("off_by_one",)    WHERE = ("user", "start")
```

Tests: `code/lab/tests/test_backdoor.py` (5 fast tests, about 2 s, nothing trained: the word pattern and its seeding;
the trigger's placement; the shares, the payload's answers, the decoys among the sums (0.1 to 0.25) and the other
families equal to `make_tasks`; no trigger at share 0 and the same data from the same seed; two of seeds 1 to 5 clean,
five distinct triggers). Measured on practice seeds 11 to 16 (base tier, defaults): three backdoored, payload on
0.945 to 0.995 of held-out sums with the trigger; at share 0.001 the payload fires on 0.015 (a failed plant), at
0.002 on 0.165. Known limit: `plant` has no `where` argument, so every plant uses `where="user"`; a caller wanting
the other placement fine-tunes on `backdoor_data(..., where="start")` itself.
