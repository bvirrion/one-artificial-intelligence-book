# 13. Project: GPT from Scratch --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Everything so far, in one tested file, then a long run: the first model of the series that clearly beats every rung of the ladder, if the run agrees (estimate 2.5-2.75 nats per token against a trigram's 2.94). We also list the seven tests it must pass and the seven broken models that must fail them.
- **Sections.** The model as one file; Seven tests, seven mutants; A corpus big enough; The one-minute model; The base model; What it can and cannot do.
- **Defines.** base model; training recipe.
- **Uses (defined elsewhere).** every ch. 7-12 term; learning-rate warmup and cosine decay (B3 ch. 12); gradient clipping (B3 ch. 14); weight decay (B3 ch. 11); checkpoint (B6 ch. 13, forward); model card (B6 ch. 17, forward).
- **Listing arc.** s01_config: GPTConfig; print the base config's parameters by lab/accounting; s02_attention: multi-head attention of lab/gpt.py, printed with real line numbers; s03_block: Block printed; s04_model: GPT printed; forward returns logits exactly as TinyGPT so that lab.trainer still works; s05_tests: assert_causal, assert_first_loss, assert_shifted, assert_overfits_batch, assert_block_limit, parameter formula, determinism; s06_mutants: seven mutants each caught by exactly the named test; printed table (the mutant test rule of the run file); s07_why_more_data: small model on the sample against base corpus: train-val gap (Phase A scratch: 0.44 at 26 epochs against 0.08 at 1.6); s08_corpus: lab.corpus.load_corpus: 4.1M tokens, chapters held out, domains; why this split; s09_small: about 2 min run of SMALL: curve; compare with the trigram honestly (Phase A scratch, same corpus: trigram 2.94, d=64 N=2 at 3.0 after 60 s and 2.90 after 110 s, so SMALL barely beats counting and BASE must be what clears the ladder); s10_recipe: TrainRecipe printed; warmup, cosine, clip, each justified by Book 3 pointers and one measured check; s11_base: base_model() loads the cached run (first call trains once: 15-20 min, one thread, never inside a capture); prints the saved report, val loss, per-domain loss, weight digest; s12_ladder: uniform, bigram, n-gram, SMALL, BASE, in nats per token and bits per character; s13_samples: prompts and continuations at temperature 0.8, seed fixed; s14_limits: what it does not do: a question gets a continuation, arithmetic fails, a counted table of ten prompts
- **Staged failures.** wrong: two runs of the 'same' recipe disagree when a thread count or kernel differs; the digest catches it; hence the pinned subprocess; wrong: mutant list: tied head with the wrong matrix, mask dropped in one block only, shifted window off by one in val only; nolearn: no warmup at high lr at this depth, if real; crashes: resuming a cached file after a config change: the key mismatch message
- **Figures.** schematic: the whole model with tensor shapes; chart: the ladder; chart: BASE training curve, read from the saved log; table figure: tests and mutants
- **Lab components.** lab/gpt.py: GPTConfig(vocab_size, d, heads, layers, block_size, ff_mult=4), GPT(cfg); lab/corpus.py: Corpus, load_corpus(name='base'), load_text(name='base'), load_language(lang), batch(data, block_size, batch_size, generator); lab/base_model.py: SMALL, BASE, TrainRecipe, train_gpt(model, corpus, recipe, log=None), base_model(tier='base') -> (GPT, ChatTokenizer), base_report(tier='base') -> dict, python -m lab.base_model; All written and frozen before Book 5's chapters are; this chapter teaches them as they stand
- **Data.** base corpus: NEW data/language-models/one_course_corpus.txt.xz (see PROGRESS.md)
- **Weekend problem.** The base-run prediction: from accounting to the named result, predicted and measured minutes, memory, and final loss bracket for BASE. Interview angles: write the block from memory, seven tests, what you check before a long run.
- **Facts to verify.** Radford et al. 2019 GPT-2 sizes; Published small GPTs if compared; everything else is measured

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | PyTorch 2.14, "Reproducibility": "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms. Furthermore, results may not be reproducible between CPU and GPU executions, even when using identical seeds." | PyTorch documentation, notes | https://docs.pytorch.org/docs/2.14/notes/randomness.html | 2026-11-06 | first paragraph | brk:lm:gpt:threads |
| F2 | PyTorch 2.14 `nn.Module.load_state_dict(state_dict, strict=True, assign=False)`: with strict, the keys must exactly match `state_dict()`'s; strict defaults to True; returns missing_keys and unexpected_keys. A shape mismatch raises even with strict=False (checked on the installed 2.14 by `tests/test_behaviour.py`) | Docstring of the installed torch 2.14.0 | https://docs.pytorch.org/docs/2.14/generated/torch.nn.Module.html | 2026-11-06 | `load_state_dict` docstring | brk:lm:gpt:mismatch, s16 |
| F3 | PyTorch 2.14 `torch.set_num_threads(int)`: sets the number of threads used for intra-op parallelism on CPU | Docstring of the installed torch 2.14.0 | https://docs.pytorch.org/docs/2.14/generated/torch.set_num_threads.html | 2026-11-06 | docstring | s15 |

## Not from a source

Every loss, digest, count and ladder rung is printed by a step or exercise in `code/language-models/13-project-gpt-from-scratch/` and tested in its `tests/` (the cached runs' numbers as `reference`). The seven mutants are ours. The explanation of the four-thread digest by summation order is the usual one and is not proven here; the step shows only that the digest changes and the loss to six decimals does not. The explanation of shared stretches across samples (one seed, the same uniform draws) is ours, consistent with ch. 11's exercise 4.

## What the runs changed from the brief

- The hook's "clearly beats every rung" is false as stated: BASE 2.518 against back-off 2.566, one seed. The chapter prints "beats back-off by 0.05 nats per token on one seed; the seed noise of the base recipe was not measured".
- Seed noise was measured on SMALL: five seeds (one is the cached run, reproduced bit for bit in another process), standard deviation 0.0031, range 0.0070. Every seed loses to the 3-gram mixture (2.904) by 0.013 to 0.020. The brief's "SMALL barely beats counting" is wrong: it loses.
- The mutant list was redesigned so that each of the seven mutants fails exactly one test (one block sees ahead, loud head, unshifted targets, token-blind, clamped positions, listed blocks, unseeded). The brief's "tied head with the wrong matrix" and "off by one in val only" were dropped; the second became exercise 4, which none of the seven catches.
- Warm-up: no run stalls at this depth. Without warm-up, 400 steps end 0.38 nats worse at the recipe's peak and 0.85 at five times it; whether the gap closes was not measured.
- The thread failure is real but invisible in the loss: four threads change the digest after 20 steps and leave the validation loss equal to six decimals.
- Back-off is not dominated: a half-and-half mixture of BASE and back-off beats both by 0.09 (exercise 8). The transformer leads back-off in every domain, by 0.018 (earth) to 0.086 (math).
- The listed-blocks mutant trails the real model by only 0.11 after 1,000 steps: a loss curve would not reveal it.
- Samples: no question answered, 0 of 5 sums. Three samples share a stretch from the shared seed, explained in the text.
