# 6. Debug Machine-Learning Code --- brief and source ledger

## Brief

- **Kind.** questions: 60, 60 pp
- **Hook.** Someone else's code, with a bug that does not crash: read the listing, name the fault, prove it with a test that fails, and give the smallest fix. Shapes and broadcasting, broken transformers, training loops, data leaks and numerics, each bug planted in a seeded script whose test fails before the fix and passes after.
- **Sections.** Shapes and broadcasting: the wrong axis, (B,) against (B, 1), view against transpose, a reduction that hides a mismatch (10); Broken transformers: masks off by one or applied too late, a missing scale, positions under a cache, a residual or a norm in the wrong place, tied weights (12); Training loops: gradients never zeroed, eval mode forgotten, a scheduler stepped at the wrong rate, accumulation not divided, parameters missing from the optimiser, a graph kept alive (12); Data and leaks: labels shifted, a shuffle that separates inputs from labels, statistics fitted on all the data, duplicates across splits, padding on the wrong side (10); Numerics: log of a softmax, the gradient of a norm at zero, float16 overflow, integer overflow in an index, in-place updates under autograd, seeds and workers (10); Test first: write the test that catches a described bug, shrink a failing case, bisect a regression (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.1; B2.10; B3.14; B3.15; B5.7; B5.13; B6.13; B6.14; B6.15; B8.24; B10.2; B11.21; B15.3; B15.10.
- **Listing arc.** stars 15/25/15/5; tags MLE, research, pretraining, applied, evals, infra; any; languages Python (NumPy, PyTorch CPU); keep clear of the interviewq boxes, exercises and weekend problems of B1.1, B2.10, B3.14-15, B5.7, B5.13, B6.13-15, B8.24, B11.21, B15.3 and B15.10 (59 boxes, and Book 3 ch. 14's staged failures); Book 20 ch. 21 above all (symptoms in words there; here the code, the test and the fix); and of Book 20 (interviews-1) and Book 21 (interviews-2, same run) stems; One Quant Book 20 (../one-quant-book/parts/interviews-3/), checked by a scratch script until the gate covers it
- **Data.** python/bug_*.py printed in the stem, python/fix_*.py in the answer; each test runs both and must fail on the bug and pass on the fix; symptoms stated in the stem in words and numbers, asserted
- **Facts to verify.** none expected: every claim is code run and asserted by the chapter's tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every symptom in a stem and every number in an answer is measured on the chapter's `bug_*` and `fix_*` files and asserted by `code/interviews-3/06-debug-ml-code/tests/test_solutions.py` (the `SYMPTOMS` table, computed by `tests/symptoms.py`). Each check in `tests/dbg_checks.py` fails on the bug and passes on the fix, against an independent route: PyTorch's attention and `nn.LayerNorm`, the lab GPT's own forward pass, gradient descent written by hand, `gradcheck`, brute-force rankings, leak-free references. Library behaviour quoted in the answers (mask conventions of `scaled_dot_product_attention` and `nn.MultiheadAttention`, the scheduler-order warning, `clip_grad_norm_` on cleared gradients, NumPy's global generator in loader workers, float16 limits) is also asserted there.
- near-ok iq:iv3:debug-ml-code:50 iq:pml:classical-forecasting:5: Book 15 asks how to check a forecasting feature for a leak; ours prints the rolling-window code, measures the leak by perturbing one day and fixes the window.
- near-ok iq:iv3:debug-ml-code:51 iq:cml:lightgbm-and-catboost:2: shared words only (rows, table, value); ours is an int32 overflow in index arithmetic.
