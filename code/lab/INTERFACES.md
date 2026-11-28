# The running project: what each book may call

`code/lab/` is a miniature frontier lab, grown book by book. Owned by the main session. **Existing files are frozen, because every printed output depends on their bytes.** New work goes in new modules, reserved here.

## Frozen (written with the pilots)

| Module | What it holds |
|---|---|
| `lab/tokenizer.py` | the small byte-pair tokeniser, taught in Book 5 ch. 3 and 6 |
| `lab/data.py` | the corpus loader and batches |
| `lab/model.py` | the one-head causal attention model of Book 5 ch. 7 |
| `lab/checks.py` | `assert_causal`, the test that catches a missing mask |
| `lab/trainer.py` | the single-process trainer (no checkpoint code) |
| `lab/ddp.py` | sockets, `all_reduce` and data parallelism on CPU processes, taught in Book 8 ch. 7 |

## Reserved at the sync (2026-11-05)

A module is frozen once its owner's stint has written it and other books have started calling it. Each writes it whole, then teaches it as it stands. The exact signatures are in each owner's `sources/<slug>/PROGRESS.md` and its brief, and `tools/check_module_names.py` keeps chapter files from shadowing these names.

| Book | Modules |
|---|---|
| 1 | `lab/gradcheck.py` (ch. 15), frozen 2026-11-05: `numeric_grad(f, x, h=1e-5)`, `check_grad(f, grad, x, tol=1e-6, names=None, h=1e-5)`, NumPy float64 only |
| 3 | `lab/micro.py` (6), `lab/images.py` (7), `lab/nets.py` (7, 9, 16, 17), `lab/debug.py` (14), `lab/attention.py` (19), `lab/toylang.py` (20), `lab/probe.py` (24) |
| 4 | `lab/rl_envs.py`, `lab/rl_stats.py` (6), `lab/rl_control.py`, `lab/rl_replay.py` (7, 12), `lab/rl_ppo.py` (10, 11, 13), `lab/rl_games.py` (16), `lab/rl_preferences.py` (15) |
| 5, in its lab stint, before anyone else needs them | `lab/gpt.py`, `lab/corpus.py`, `lab/chat.py`, `lab/base_model.py`, `lab/sampling.py`, `lab/accounting.py`, `lab/invariants.py`, `lab/baseline.py`, `lab/schedules.py` |
| 5, later | `lab/retrieval.py`, `lab/needle.py`, `lab/modern.py` |
| 6 | `lab/crawl.py`, `lab/extract.py`, `lab/langid.py`, `lab/quality.py`, `lab/dedup.py`, `lab/shards.py`, `lab/privacy.py`, `lab/pipeline.py`, `lab/checkpoint.py`, `lab/runlog.py`, `lab/run.py`, `lab/scaling.py`, `lab/runplan.py` |
| 8 | `lab/collectives.py`, `lab/objectstore.py`, `lab/distckpt.py`, `lab/supervise.py`, `lab/schedsim.py`, `lab/minislurm.py`, `lab/kubesim.py`, `lab/clustersim.py`, `lab/tracker.py`, `lab/configs.py`, `lab/researchkit.py` |
| 9 | `lab/tasks.py`, `lab/sft.py`, `lab/lora.py`, `lab/conversations.py`, `lab/assistant.py`, `lab/pocket.py`, `lab/rollouts.py`, `lab/preference.py`, `lab/rl_llm.py`, `lab/principles.py`, `lab/raters.py`, `lab/reasoning.py`, `lab/tinycode.py`, `lab/env_kit.py`, `lab/rl_infra.py`, `lab/curricula.py`, `lab/spec.py`, `lab/refusal.py`, `lab/tool_env.py`, `lab/distill.py`, `lab/behaviour.py`, `lab/fault_bench.py` |
| 10 | `lab/kv.py`, `lab/quant.py`, `lab/speculative.py`, `lab/grammar.py`, `lab/export.py`, `lab/trace.py`, `lab/servesim.py`, `lab/pyengine.py`, `lab/engine_ctl.py`, `lab/loadgen.py`, `lab/verify.py`, `lab/engine/` |

`lab/schedules.py` holds `warmup_cosine(step, total_steps, warmup_steps, lr, min_lr=0.0)`. Book 5's lab stint writes it, since `base_model` needs it, and Book 3 ch. 12 teaches it as it stands.

**Book 5's interface,** frozen when its lab stint reports, is the contract for Books 6, 8, 9 and 10:

Written by Book 5's lab stint, 2026-11-05, for `code/lab/INTERFACES.md`. Files stay byte-identical from here: the cache key of the base runs hashes `lab/gpt.py`, `lab/base_model.py`, `lab/corpus.py` and `lab/schedules.py`, so a comment edited in any of them retrains. `from lab.base_model import base_model`; `lab/__init__.py` stays empty.

Notation: $n_v$ `vocab_size`, $T$ a length, $T_{\max}$ `block_size`, $B$ `batch_size`, $d$, $h$ `heads`, $d_h = d/h$ `head_d`, $N$ `layers` ("block", never "layer"), $d_{\mathrm{ff}} = m d$ with `ff_mult` $= m$, $L$ loss in nats per token. Model format: `d=128, h=4, N=4, T=128`.

## `lab/gpt.py`

```python
GPTConfig(vocab_size, d, heads, layers, block_size, ff_mult=4)   # frozen dataclass; .head_d; ValueError unless h divides d
init_weights(module, std=0.02)                                   # for model.apply
GPT(cfg)    # .cfg .token .position .blocks .norm .head; forward(ids) -> logits (B, T, n_v); features(ids) -> (B, T, d)
Block(cfg)  # .norm1 .attention .norm2 .feed_forward
CausalSelfAttention(cfg)  # .query .key .value .out .future .heads .head_d; split(x): (B, T, d) -> (B, h, T, d_h)
```

- **Forward:** `x = x + attention(norm1(x))`, then `x + feed_forward(norm2(x))`; final `norm`, then `head`. Pre-normalised, no dropout, so no train or eval mode to get wrong. Scores are scaled by $\sqrt{d_h}$.
- **`feed_forward`** is `nn.Sequential(Linear(d, m d), GELU(), Linear(m d, d))`, so its last linear is `feed_forward[2]`. GELU has `approximate="none"`, the exact erf.
- **Biases:** none on `query`, `key`, `value`, `out` or `head`; biases on both feed-forward linears and all norms. **`head` is not tied** to `token`, and it is replaceable (`model.head = nn.Linear(d, 1)`, for a reward model); `features(ids)` gives what it reads.
- **Init:** `GPT.__init__` ends with `self.apply(init_weights)`: normal(0, 0.02) on every linear weight and embedding table, zero biases, norms at gain 1 and shift 0. No residual scaling. Override by `model.apply(fn)`. The residual branches are `.blocks[i].attention.out` and `.blocks[i].feed_forward[2]`.
- **Sizes:** any $h$ dividing $d$, any $T \le T_{\max}$; $T > T_{\max}$ raises `IndexError` from `position`. `block_size` can be raised for an untrained latency model; each block then holds a $T_{\max}^2$ boolean mask.
- **`state_dict`** holds parameters only (the mask `future` is a non-persistent buffer). Keys: `token.weight`, `position.weight`, `blocks.b.norm1.{weight,bias}`, `blocks.b.attention.{query,key,value,out}.weight`, `blocks.b.norm2.{weight,bias}`, `blocks.b.feed_forward.{0,2}.{weight,bias}`, `norm.{weight,bias}`, `head.weight`.
- **No padding mask.** Batch generation by equal prompt length.
- Works with the frozen `lab.trainer.train`, `evaluate`, `sample` and `lab.checks.assert_causal`, **but pass `block_size=`**: their default of 32 silently trains a longer model on short windows.

## `lab/schedules.py`

```python
warmup_cosine(step, total_steps, warmup_steps, lr, min_lr=0.0) -> float
```

`step` counts from 0. Rise: `lr * (step + 1) / warmup_steps`, so the first step is not zero, and step `warmup_steps - 1` is at `lr`. Then cosine from `lr` at `warmup_steps` to `min_lr` at `total_steps`, and `min_lr` after. With `warmup_steps=0` it equals `CosineAnnealingLR` (tested). Book 3 ch. 12 teaches it as it stands.

## `lab/chat.py`

```python
SPECIALS  # dict name -> id: begin 512, system 513, user 514, assistant 515, end 516, pad 517, tool_call 518,
          # tool_result 519, reserved_0..reserved_7 520-527. The base corpus never holds them.
ROLES     # system, user, assistant, tool_call, tool_result
load_tokenizer() -> ChatTokenizer       # frozen merges_512.json; vocab_size 528
ChatTokenizer(merges)                   # a lab.tokenizer.Tokenizer; refuses any size but 512 before specials
  .encode(text)                         # the frozen tokeniser's; never a special, even on the literal "<|user|>"
  .encode_special(name) -> int
  .decode(ids), .token_text(i)          # a special prints as <|name|>
  .render(messages, open_reply=False) -> ids   # messages: [{"role": r, "content": s}]
  .parse(ids) -> messages               # inverse of render; ignores trailing pad; the last message may be unfinished;
                                        # ValueError on a malformed sequence
```

Template: `<|begin|> <|role|> content <|end|> <|role|> content <|end|> ...`, and `open_reply=True` adds `<|assistant|>`. Content is encoded per message.

## `lab/corpus.py`

```python
LANGUAGES = ["en", "fr", "nl", "es", "pt", "id", "hi", "ar"]
Corpus(tok, train, val, domains=[])     # tok ChatTokenizer; train, val long tensors; domains list of Span
Span(domain, doc_id, split, start, end) # NamedTuple: the tokens are getattr(corpus, split)[start:end]
load_corpus(name="base") -> Corpus      # "base" or "sample" (frozen sample, cut by lab.trainer.split, no spans)
load_text(name="base") -> str           # "base", "sample" or "code"
load_documents(name="base", split=None) -> [(domain, doc_id, text)]   # split "train" or "val" filters
load_language(lang) -> str              # paragraphs split by blank lines, same index = same paragraph in all eight
batch(data, block_size, batch_size, generator) -> (x, y)   # one torch.randint draw; y is x one token later
```

- A document is a chapter. `doc_id` is `physics/grade-10/03-refraction`. Domains: `math`, `physics`, `biology`, `chemistry`, `earth`, `quant`.
- **Held-out rule, frozen:** within each domain, chapters in sorted path order, indices 9, 19, 29... are `val`. A paragraph seen once in the whole corpus is never repeated, so no exact paragraph lies on both sides.
- Documents are encoded one at a time; the result equals encoding the whole text, since each ends in a blank line and pieces do not cross it.
- Data, made once by `data/language-models/make_base_corpus.py`, which refuses to overwrite without `--force`: `one_course_corpus.txt.xz`, `one_course_corpus.index.tsv`, `languages/*.txt.xz`, `code_sample.txt.xz`. Licences in `data/language-models/LICENSES.md`.

## `lab/base_model.py`

```python
TINY, SMALL, BASE      # GPTConfig(528, 16, 2, 1, 16), (528, 64, 2, 2, 64), (528, 128, 4, 4, 128)
TIERS                  # {"tiny", "small", "base"} -> (GPTConfig, TrainRecipe)
TrainRecipe(steps, batch_size, lr, warmup, clip=1.0, weight_decay=0.01, seed=1, eval_every=500)
decay_groups(model, weight_decay) -> [decayed group, undecayed group]
recipe_lr(recipe, step) -> warmup_cosine(step, recipe.steps, recipe.warmup, recipe.lr)
train_gpt(model, corpus, recipe, log=None) -> lab.trainer.History
full_loss(model, data, block_size=None, batch_size=32) -> float     # every token once, windows side by side
domain_losses(model, corpus, split="val") -> dict
base_model(tier="base") -> (GPT, ChatTokenizer)   # a fresh trainable copy; global random state unchanged
base_report(tier="base") -> dict
is_cached(tier="base") -> bool                    # to refuse a cold run instead of starting one
python -m lab.base_model [--tier tiny|small|base] # trains if cold, prints the report without the curve
```

- **Recipes:** `small`: 5000 steps, B=16, peak lr 2e-3, warmup 250. `base`: 11000 steps, B=8, peak lr 2e-3, warmup 550. `tiny`: 20 steps, B=8, for tests of the cold path, about 8 s.
- **`log(step, loss, lr, grad_norm)`** is called after each optimiser step. `step` counts from 0, `grad_norm` is the norm **before** the clip. It consumes no randomness, and neither does evaluation (`lab.trainer.evaluate` has its own generator): a test shows that both leave the digest unchanged.
- **Weight decay:** `p.ndim >= 2` decays, which means linear weights and both embedding tables. Biases and norm gains do not. AdamW with PyTorch's other defaults (betas 0.9, 0.999; eps 1e-8). The clip is `clip_grad_norm_` over all parameters.
- **History:** at each `eval_every` and at the end: `steps` (updates done), `train` (mean loss since the last record), `val` and `last` (`lab.trainer.evaluate`: 256 fixed windows, all positions and last position).

**RNG order, frozen.** A separate loop that does this reproduces the digest bit for bit (tested, with an extra draw as the mutant):

```python
torch.manual_seed(recipe.seed)                   # the only use of the global generator
model = GPT(cfg)
g = torch.Generator().manual_seed(recipe.seed)
opt = torch.optim.AdamW(decay_groups(model, recipe.weight_decay), lr=recipe.lr)
for step in range(recipe.steps):
    for group in opt.param_groups:
        group["lr"] = recipe_lr(recipe, step)
    x, y = batch(corpus.train, cfg.block_size, recipe.batch_size, g)   # one draw per step
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), recipe.clip)
    opt.step()
digest = lab.ddp.digest(model)
```

Digits hold under the pins of `lab.runcache.PINNED` (the same as `tools/capture_output.py`). `base_model()` always trains under them.

**Report keys:** `tier`, `config`, `recipe`, `torch`, `digest`, `parameters`, `steps`, `tokens_seen`, `epochs`, `seconds`, `ms_per_step`, `train` (`evaluate` on train), `val` (`full_loss` on all of val: compare this with the ladder), `val_fixed_windows`, `val_last_position`, `val_by_domain`, `chars_per_token`, `bits_per_char`, `curve` (`steps`, `train`, `val`, `last`). `seconds` and `ms_per_step` come from a loaded machine, so never print them as a claim.

**Cache:** `.lab-cache/<tier>-<key>.{pt,json,log,lock}`. A cold `base` takes longer than `capture_output.py`'s 900 s: run the CLI first, and steps only load. CI has no cache, so tests that load `small` or `base` are `reference`, each beside an unmarked test on an untrained model or on `tiny`.

## `lab/runcache.py` (added, public)

```python
PINNED                                 # the environment of tools/capture_output.py
cache_dir() -> Path                    # .lab-cache, or $LAB_CACHE
fingerprint(*parts) -> str             # 12 hex digits: a Path by its bytes, anything else by repr
atomic_save(obj, path); atomic_json(obj, path)   # temporary file, then os.replace
cached_run(stem, command, outputs=(".pt", ".json"), cwd=ROOT) -> Path   # the cache directory
```

`cached_run` returns at once if every `<stem><suffix>` exists. Otherwise it takes `flock` on `<stem>.lock`, runs `command` under `PINNED` at nice 19 with stdout and stderr in `<stem>.log`, and raises `RuntimeError` with the log's end if it fails or leaves a result missing. The child inherits the lock, so a waiter keeps waiting if the caller dies. The command writes its results itself, with `atomic_save` and `atomic_json`, the last suffix last. It does not set a cgroup cap: long CLI runs add `systemd-run` themselves.

## `lab/sampling.py`

```python
generate(model, ids, n, *, temperature=1.0, top_k=None, top_p=None, repetition_penalty=1.0, stop=(), block_size=None,
         seed=2) -> ids     # ids (B, T) in, (B, T + at most n) out
filter_logits(logits, temperature=1.0, top_k=None, top_p=None)   # logits (B, n_v); temperature > 0
penalise_repeats(logits, ids, penalty)
```

Order per step: crop to `block_size or model.cfg.block_size`, repetition penalty, then `temperature == 0` is argmax and draws nothing, else temperature, top-k, top-p, softmax, and one `torch.multinomial(probs, 1, generator=g)` for the batch. At the defaults it equals frozen `lab.trainer.sample` token for token. Top-p keeps the token that crosses the threshold and never empties. A row that writes a `stop` token keeps it, repeats it to stay rectangular, and generation ends when all rows have stopped.

## `lab/accounting.py`

```python
parameters(cfg) -> dict                # token position attention feed_forward norms head total
flops(cfg, T, B=1) -> dict             # embedding attention feed_forward norms residuals head total
memory_bytes(cfg, B, T, dtype_bytes=4, optimiser="adamw") -> dict   # parameters gradients optimiser activations total
arithmetic_intensity(cfg, T) -> float  # forward FLOPs per byte of parameters and activations
step_time(cfg, B, T, gflops) -> float  # gflops: forward FLOPs per second of whole training steps, measured
```

A MAC of a matrix product is 2 FLOPs. Softmax 3 per element, LayerNorm 7 per feature, GELU 1 per element, biases 1 per element. Rules in the module's docstring. `optimiser` is `"adamw"` (2 copies), `"sgd"` or `None` (0).

## `lab/invariants.py`

```python
assert_first_loss(model, vocab_size, length=16, margin=0.25, seed=0)
assert_shifted(train_fn, vocab_size=16, block_size=16, seed=0)   # train_fn(model, tokens) trains in place
assert_overfits_batch(model, x, y, steps=300, lr=3e-3, below=0.5)   # on a copy
assert_block_limit(model, block_size=None)
assert_parameter_count(model)
assert_deterministic(run)              # run() returns a fingerprint
```

With frozen `lab.checks.assert_causal` (pass `length=block_size`), these are ch. 13's tests.

## `lab/baseline.py`

```python
ngram_val_loss(tokens, n, vocab_size, weights=None, k=0.1, val=None) -> float
backoff_val_loss(tokens, n, vocab_size, strength, val=None) -> float
fit_weights(tokens, n, vocab_size, k=0.1, rounds=30) -> list[float]
fit_backoff(tokens, vocab_size, orders=(3, 4, 5, 6), strengths=(1, 3, 10, 30, 100, 300)) -> (n, strength)
score_ladder(tokens, vocab_size, val=None, k=0.1, top=5) -> dict   # uniform unigram bigram 3-gram 4-gram 5-gram backoff best
```

Without `val`, `tokens` is cut as `lab.trainer.split` cuts it. With `val`, `tokens` is the counted text: `score_ladder(corpus.train, 528, val=corpus.val)`. At `n=2` it agrees with frozen `bigram_val_loss`. **`backoff` is an addition to the proposal:** see the ladder below.

## The real runs (2026-11-05, one thread, nice 19, others running)

| Tier | Config | Parameters | Steps, B | Tokens seen | Epochs | Time | ms/step | Train | Val | Bits/char | Digest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `small` | d=64, h=2, N=2, T=64 | 171,264 | 5000, 16 | 5,120,000 | 1.38 | 139 s | 27.8 | 2.899 | 2.924 | 2.12 | `6a5b95086912` |
| `base` | d=128, h=4, N=4, T=128 | 942,848 | 11000, 8 | 11,264,000 | 3.04 | 1225 s | 111 | 2.466 | 2.518 | 1.83 | `8a54a4405abe` |

`small` was trained twice in separate processes, with the same digest. `base` was trained once.

**Ladder on the base corpus,** `score_ladder(corpus.train, 528, val=corpus.val)`, nats per token: uniform 6.269, unigram 5.289, bigram 3.641, 3-gram 2.904, 4-gram 2.900, 5-gram 2.900, back-off (n=6, strength 100) 2.566. Frozen sample, `score_ladder(tokens, 512)`: uniform 6.238, unigram 5.257, bigram 3.691, 3-gram 3.445, back-off 3.011.

So **BASE beats back-off by 0.05 nats, and SMALL loses to the 3-gram mixture by 0.02.** One seed each.

**BASE val by domain:** math 2.302, quant 2.416, chemistry 2.532, physics 2.583, earth 2.592, biology 2.820.

**Corpus:** 8,155,729 characters, 2,247,248 bytes as xz, 4,116,302 tokens (3,710,719 train, 405,583 val), 1,353 documents (133 held out), 1.98 characters per token.

## Changes from the proposal

- **`lab/runcache.py` is new and public,** as Book 6 asked. `base_model.py` uses it.
- **The ladder has a back-off rung** (`backoff_val_loss`, `fit_backoff`). Mixtures of counts stall at 2.90. Fifteen lines of back-off reach 2.57, so a ladder without it would have overstated BASE's lead by a factor of seven.
- **`TrainRecipe` gains `eval_every=500`.** It does not change the weights.
- **A `tiny` tier,** so that CI can test the cold path. `is_cached(tier)`, so that a caller can refuse a cold run (Book 10's `lab.export`). `GPT.features(ids)`, for Book 9.
- **`load_language` is aligned by paragraph,** not only by chapter, since the editions turned out to agree block for block in most chapters. Chapters that disagree are left out.
- **`load_corpus("sample")`** and `load_text("sample")`, `load_text("code")` are added. `load_documents` takes `split=`.
- **The mask is a non-persistent buffer,** unlike frozen `lab/model.py`, so that `state_dict` holds weights only.

## Frozen by Books 11 and 16–18 (2026-11-13/14)

Signatures, data formats and an example call for each module are in its owner's `sources/<slug>/LAB_INTERFACE.md`, under its `FROZEN` heading. Read that file before calling a module.

| Owner | Modules |
|---|---|
| Book 11 (`sources/evaluation/LAB_INTERFACE.md`) | `lab/evalstats.py`, `lab/harness.py`, `lab/agentsuite.py` |
| Book 16 (`sources/agents/LAB_INTERFACE.md`) | `lab/tools.py`, `lab/agent.py`, `lab/sandbox.py`, `lab/toyrepo.py`, `lab/llm.py`, `lab/websim.py`, `lab/agentkit.py`, `lab/context.py`, `lab/rag.py`, `lab/memory.py`, `lab/coder.py`, `lab/desktop.py`, `lab/mcp_lite.py` |
| Book 17 (`sources/alignment/LAB_INTERFACE.md`) | `lab/interp.py`, `lab/directions.py`, `lab/monitor.py`, `lab/refuser.py`, `lab/backdoor.py`, `lab/sae.py`, `lab/transcoder.py` |
| Book 18 (`sources/safeguards/LAB_INTERFACE.md`) | `lab/guarded.py`, `lab/safety_classifiers.py`, `lab/attacks.py`, `lab/abuse.py`, `lab/dp.py`, `lab/injection.py`, `lab/poisoning.py`, `lab/privacy_attacks.py`, `lab/redteam.py` |

Known defects in these frozen modules, to be fixed only after the run: `lab/harness.py`'s cache key leaves out the batch size; `lab/sandbox.py` has a time-of-check to time-of-use race; `lab/evalstats.py`'s clustered normal intervals can leave [0, 1]; `lab/memory.py`'s `embed` collides at dimension 512.

## Reserved at the sync of Books 12–15 and 20 (2026-11-14)

These names are reserved now, before their files exist, so that no step or exercise file takes them. Each owner writes the interface into `sources/<slug>/LAB_INTERFACE.md` under `FROZEN <date> <time>: lab/<name>.py`.

| Owner | When | Modules |
|---|---|---|
| Book 12 | lab stint, first group, before ch. 1 | `lab/diffusion.py`, `lab/flowmatch.py`, `lab/denoisers.py`, `lab/gentrain.py`, `lab/vae.py` |
| Book 12 | lab stint, second group | `lab/toy2d.py`, `lab/genmetrics.py`, `lab/scenes.py` (32×32 captioned scenes) |
| Book 12 | with ch. 6 and 17 | `lab/genzoo.py`, `lab/maskdiff.py` |
| Book 13 | lab stint, before ch. 1 | `lab/audio.py`, `lab/speech.py`, `lab/clips.py` |
| Book 13 | with their chapters | `lab/scene_qa.py`, `lab/videogen.py`, `lab/vocoder.py`, `lab/asr.py`, `lab/tts.py`, `lab/codec.py`, `lab/vit.py`, `lab/clip_small.py`, `lab/vlm.py` |
| Book 14 | with their chapters | `lab/camera.py`, `lab/detscenes.py` (64×64 scenes with boxes, masks, depth and tracked clips; renamed from `scenes.py`), `lab/detection.py`, `lab/arm.py`, `lab/arm_contact.py`, `lab/molgraphs.py` |
| Book 15 | with their chapters | `lab/shopworld.py`, `lab/featurestore.py`, `lab/shopservice.py`, `lab/driftdetect.py`, `lab/recsim.py`, `lab/rankmetrics.py`, `lab/expsim.py`, `lab/forecasting.py` (not `forecast`, which Book 18 ch. 13 uses for an exercise file) |
| Book 20 | none | its scripts are `code/interviews-1/NN-*/python/iv_*.py` |

## Frozen by Books 12–15 (2026-11-14/16)

Signatures, data formats and an example call for each module are in its owner's `sources/<slug>/LAB_INTERFACE.md`. Read that file before calling a module.

| Owner | Modules |
|---|---|
| Book 12 (`sources/generative-images/LAB_INTERFACE.md`) | `lab/diffusion.py`, `lab/flowmatch.py`, `lab/denoisers.py`, `lab/gentrain.py`, `lab/vae.py`, `lab/toy2d.py`, `lab/genmetrics.py`, `lab/scenes.py`, `lab/genzoo.py`, `lab/maskdiff.py` |
| Book 13 (`sources/generative-media/LAB_INTERFACE.md`) | `lab/audio.py`, `lab/speech.py`, `lab/clips.py`, `lab/stepruns.py`, `lab/videogen.py`, `lab/spacetime.py`, `lab/longvideo.py`, `lab/videometrics.py`, `lab/vocoder.py`, `lab/codec.py`, `lab/vit.py`, `lab/scene_qa.py`, `lab/clip_small.py`, `lab/vlm.py`, and `lab/asr.py` and `lab/tts.py` (these two have no LAB_INTERFACE entry: their module docstrings are the interface) |
| Book 14 (`sources/vision-robotics-science/LAB_INTERFACE.md`) | `lab/camera.py`, `lab/detscenes.py`, `lab/detection.py`, `lab/arm.py`, `lab/arm_contact.py`, `lab/molgraphs.py` |
| Book 15 (`sources/production-ml/LAB_INTERFACE.md`) | `lab/shopworld.py`, `lab/featurestore.py`, `lab/shopservice.py`, `lab/driftdetect.py`, `lab/recsim.py`, `lab/rankmetrics.py`, `lab/expsim.py`, `lab/forecasting.py` |

Known defects, to be fixed only after the run:
- `lab/stepruns.py` fingerprints only the code from `def train(` down to its mark. A helper defined above `train` can change without a retrain, and one defined below the mark raises a NameError in the worker. Its import regex does not read `from lab import x as y`, so such a module is left out of the cache key (Book 13).
- `lab/shopworld.py`: 95 good orders have a negative account or card age (down to −0.903 days), because `_genuine` makes a user eligible from the start of their sign-up day. Book 15 ch. 4 teaches it as a finding (Book 15).

## Reserved at the sync of Books 7, 21 and 22 (2026-11-27)

Reserved before their files exist, as above. Each is frozen in `sources/hardware/LAB_INTERFACE.md` under `FROZEN <date> <time>: lab/<name>.py`.

| Owner | When | Modules |
|---|---|---|
| Book 7 | lab stint, before ch. 1 | `lab/gpusim.py` (a SIMT simulator that counts, never times: warps, shared memory, sectors, bank conflicts, races) |
| Book 7 | with ch. 1, 2, 5, 21 and 24 | `lab/timing.py` (not `bench`, an exercise name in Book 11 ch. 4 and 5), `lab/cachesim.py`, `lab/roofline.py`, `lab/netsim.py`, `lab/perfmodel.py` |
| Books 21, 22 | none | their scripts are `code/interviews-N/NN-*/python/iv_*.py` (Book 22 also `bug_*.py`, `fix_*.py`, `cpp/`, `rust/`) |

