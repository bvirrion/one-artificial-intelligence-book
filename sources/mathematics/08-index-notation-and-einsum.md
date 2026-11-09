# 8. Index Notation and Einsum --- brief and source ledger

## Brief

- **Kind.** lesson (15 pp)
- **Hook.** One line, np.einsum('bij,bjk->bik', A, B), replaces two nested loops, and it stays readable when the arrays have four axes. Two letters swapped in that line can run and give the wrong answer.
- **Sections.** Sums written with indices; The einsum rules; Tensors and axes; Batches; Silent mistakes, and the test that finds them; The order of a chain; Reading and writing einops.
- **Defines.** tensor; index notation; free index; summation index; einsum.
- **Uses (defined elsewhere).** attention and multi-head reshape (Book 3 ch. 19, Book 5 ch. 7: used as shapes only, with a pointer); convolution patches (Book 3 ch. 16, not defined here).
- **Listing arc.** s01 the dot product as a sum over i, written as a loop; s02 einsum for dot, matrix-vector and matrix-matrix, each asserted equal to its loop; s03 the rules: a repeated index is summed, an output index stays. Trace, transpose, outer, sum over an axis; s04 a 20-line mini_einsum using itertools, for two inputs, so that nothing is magic; it matches np.einsum; s05 a tensor of shape (batch, time, dim): what each axis means, and naming them; s06 batched dot: 'bi,bi->b' against (a * b).sum(1); s07 batched product: 'bij,bjk->bik' against @; s08 drop an output index: 'ij,jk->i' silently sums over k; s09 inconsistent sizes: 'ij,jk' with a mismatch, the real error; s10 swap two axes on a batch whose sizes happen to be equal: no error, wrong numbers. The method: test every tensor line with distinct sizes, such as 2, 3, 5, 7. The same line now raises; s11 np.einsum_path on 'ij,jk,kl->il': the plan and its operation count, with and without optimize; one laptop timing; s12 einops.rearrange 'b t d -> b t h e': split a width into heads; the naive reshape without a transpose scrambles the tokens, and the assert shows it; s13 reduce and repeat; cut a picture into patches with rearrange, using the crop of ch. 3; s14 read four lines as they appear in real code (Gram matrix, pairwise cosine, trace of a covariance, a bilinear form), written fresh for this book, each with its checking loop; Laptop: instant apart from s11; MEASURED.txt for that step, with operation counts as the printed comparison
- **Staged failures.** wrong: a dropped output index; crashes: inconsistent sizes; wrong: axes swapped where sizes are equal; wrong: reshape where a transpose was needed
- **Figures.** schematic: which axes meet, for 'bij,bjk->bik'; chart: operations of a chain by plan; image grid from the crop: a picture and its patches (matrix plots from CSV)
- **Data.** Synthetic; the china.jpg crop of ch. 3.
- **Weekend problem.** The price of a line of einsum. Named result: the path-cost rule, the product of all distinct index sizes in a pairwise step, and the saving on a 4-tensor chain, predicted then checked with np.einsum_path.
- **Facts to verify.** Einstein 1916 for the summation convention (primary or reputable reproduction); NumPy einsum and einsum_path docs (optimize default); einops docs and Rogozhnikov's ICLR 2022 paper; opt_einsum (Smith and Gray, JOSS 2018), which einsum's path options derive from, if stated

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | einsum: a repeated label is summed; implicit mode orders output letters alphabetically, so 'ij,jh' gives the transpose of the product; optimize defaults to False; True means greedy | NumPy reference, numpy.einsum | https://numpy.org/doc/stable/reference/generated/numpy.einsum.html | 2026-11-05 | "Whenever a label is repeated it is summed"; "the axes of the output are reordered alphabetically"; optimize "Defaults to False" | Rules; order of a chain |
| F2 | einsum_path: default greedy; greedy "Equivalent to the 'optimal' path for most contractions"; FLOP report format | NumPy reference, numpy.einsum_path | https://numpy.org/doc/stable/reference/generated/numpy.einsum_path.html | 2026-11-05 | Quoted in the problem | Order of a chain; problem Q14 |
| F3 | Einstein 1916, Annalen der Physik 49, 769-822, section 5: an index appearing twice in a term is summed, and the sign is dropped | Wikisource, translation by S. N. Bose (1920) | https://en.wikisource.org/wiki/The_Foundation_of_the_Generalised_Theory_of_Relativity | 2026-11-05 | Passage: "wherever the index in any term of an expression appears twice, it is to be summed over all of them". The search result on the Princeton Einstein Papers said this is the first time in print, and that page could not be read, so the chapter does not say first | Sums written with indices |
| F4 | Rogozhnikov, Einops, ICLR 2022 oral; abstract says common operations can silently break tensor structure | ICLR virtual site | https://iclr.cc/virtual/2022/oral/6603 | 2026-11-05 | Abstract read | einops section |
| F5 | rearrange includes transpose and reshape, with a splitting example | einops docs | https://einops.rocks/api/rearrange/ | 2026-11-05 | "a reader-friendly smart element reordering" | einops section |
| F6 | Smith and Gray, opt_einsum, JOSS 3(26), 753, 2018, DOI 10.21105/joss.00753 | JOSS | https://joss.theoj.org/papers/10.21105/joss.00753 | 2026-11-05 | Title, authors, volume seen in the search result | Further reading only. Whether NumPy's path options derive from it was not checked, so not stated |

## What the experiments changed

- `np.einsum_path` counts multiplications and additions: its counts are 2 times ours at a pairwise step, and (number of inputs) times ours with no plan.
- On random chains of five matrices (dimensions 2 to 59), greedy lost to optimal on 368 of 500, by up to 17.74 times. The chain was a poor case for it; the documentation's "most contractions" is general and is not refuted. The problem says so.
- The timing ratio of the big chain is close to 10 where the rule says 37: the rule counts multiplications, not time.
- The expansion for squared distances returned -2.0 where the truth was 3e-6: exercise 7 gained a rounding part.
- Reshape alone on a colour picture: 0 of 24 patches right, and each patch is slices of the top rows.
