# Book 5 figure check (each read on its own page at 130 dpi)

| Chapter | Figure | Page read | Finding |
|---|---|---|---|
| 1 | bigram heatmap | 10 | First read: tick labels were off by one with `xtick distance`, the space row unlabelled. Fixed with an explicit tick list; reread, h-e, comma-space and newline-newline now fall on the right cells |
| 1 | counting window | 13 | ok |
| 1 | perplexity against order | 15 | ok; legend clear of curves |
| 1 | copied windows | 16 | ok; matches s12's printed shares |
| 2 | skip-gram window | 28 | First read: arrows overlapped word boxes; fixed, reread ok |
| 2 | PCA of word vectors | 33 | First read: labels collided; relabelled to 15 words with a legend; ok |
| 2 | analogy accuracy bars | 36 | ok |
| 2 | implicit-matrix scatter | 38 | ok; dashed line is equality |
| 3 | merge tree over ` temperature` | 39 | ok; trees checked against merges_512.json |
| 3 | tokens per character against vocabulary | 42 | ok; the two lines nearly coincide, as the table says |
| 3 | paragraph coloured by token | 43 | ok; no firm or person in the paragraph (a satellite mission name) |
| 4 | one Hindi syllable at three levels | 51 | First read: row labels clipped by the boxes; moved left, top text shortened |
| 4 | price by language under three tables | 58 | ok; legend clear of the Hindi bars |
| 4 | loss per token against size of the text | 61 | First read: right y label touched the left axis; narrower panels and more gap |
| 5 | exact search time against N | 67 | ok; log axes, slope about 1 |
| 5 | IVF lists and nprobe | 70 | ok; schematic |
| 5 | HNSW layers and a greedy path | 74 | ok; schematic |
| 5 | recall against queries per second | 77 | First read: legend hid IVF's first point; moved to lower left |
| 6 | pipeline schematic | 84 | First read: notes misaligned under boxes of unequal height, grey arrow crossed a box; equal boxes, notes on one line, arrow above; reread ok |
| 6 | token lengths | 85 | ok; legend clear of bars |
| 6 | score ladder, two units | 94 | First read: rung labels touched; wider axis, smaller labels; reread ok |
| 8 | pre-norm block schematic | 123 | ok; branches read normalised copies, residual line clean |
| 8 | ablation ladder, two seeds | 128 | ok; rotated labels clear; back-off line marked as a guide |
| 9 | sinusoid heatmap | 137 | First read: caption set beside the picture (no blank line before \omcaption); fixed; stripes explained in caption; reread ok |
| 9 | rotation schematic | 139 | First read: angles not to scale (42 degrees for 2 omega = 34); redrawn from m omega, n omega with omega = 0.3; caption placement fixed; reread ok |
| 9 | loss past the block | 142 | First read: "end of training windows" label over the curves; ymin lowered, label below them; reread ok |
| 10 | shifted-targets schematic | 150 | ok; arrows from x_{t+1} to y_t, one window, labels clear |
| 10 | learning-rate sweep | 158 | First read: legend over the curves, "unigram, chapter 6" label clipped by the 0.3 curve; legend moved above the plot in four columns, label raised; reread ok |
| 10 | train and validation against epochs | 159 | ok; back-off line in the legend; step-0 point off the scale, said in the caption |
| 11 | next-token distribution at three temperatures | 171 | First read: linear scale hid the tail, nucleus label touched its line; log scale, labels above the lines, ymax raised; reread ok |
| 11 | loss on the samples against temperature | 176 | ok; real-text lines in the legend; crossings match the caption |
| 11 | log-probability by position | 177 | ok; legend above the plot; four curves distinct |
| 12 | parameter shares against width | 186 | ok; legend above the plot in four columns; base model's 14 % matches s02 |
| 12 | predicted against measured step time | 193 | ok; all points below the diagonal, base model second; log-log ticks readable |
| 12 | intensity against sequence length | 194 | ok; T=1 point on the axis at 0.5; three curves distinct; peaks match s10 |
| 13 | the base model with tensor shapes | 204 | First read: shape labels beside the boxes, not the arrows; attention drawn above feed-forward against the upward flow; a label touched the final norm. Labels moved onto the arrows, sublayers swapped, boxes spaced; reread ok |
| 13 | base run curve | 212 | First read: x labels at 10 000 and 11 000 collided, the first training point was clipped. Ticks every 2 000, ymax 4.6; reread ok |
| 13 | the ladder | 213 | First read: the top value label touched the frame, tick labels crowded. ymax 7.4, footnote-size labels; reread ok |
| 14 | SwiGLU as a feed-forward network | 224 | First read: the output arrow ended unlabelled. Label "output, width d" added; branches, product and labels clear; ok |
| 14 | each variant's gain with half ranges and the half-floor band | 230 | ok; rows in table order, rmsnorm inside the band, tied left of it, error bars visible on every bar |
| 15 | published widths against depths, and head widths against widths | 236 | First read: labels at the top right collided with each other and with the right panel's tick label; Pythia's label crossed the fit line; the right panel's year strip hid points. Per-label anchors, wider x range, right panel replaced by head width against width with fewer ticks; reread ok |
| 15 | depth-width sweep with seed ranges | 238 | ok; error bars visible though tiny against the gaps, which is the point the caption makes |
| 16 | query heads and the key-value heads they read | 248 | ok; three panels, arrows from each kv box to its queries, cache counts under each |
| 16 | receptive field of two windowed blocks | 253 | First read: the shading was upside down (the input row had one shaded node, the output row seven). Condition reversed; reread ok: output 1, block 1 four, input seven, brace over 7 positions |
| 16 | copy accuracy against distance | 255 | First read: the legend sat over the window-8 drop at 12-13. Legend moved left into the empty middle; reread ok, both reach lines and chance line visible |
| 16 | loss against cache bytes | 256 | First read: labels "1 group"/"window 16" and "2 groups"/"4 heads" overlapped, top points near the frame. Per-label anchors, ymax 3.41; reread ok |
| 17 | time per token against length, log-log, measured | 262 | First read: the legend in the top left hid the RWKV-style line at 64 and 128 tokens. Legend moved above the plot in two columns; reread ok, all four lines and the three crossings visible |
| 17 | attention weights against a carried state (schematic) | 263 | ok; line widths for the weights on the left, decay labels a on each arrow on the right, captions under each panel |
| 17 | bytes kept while generating against tokens | 272 | ok; legend over empty space, the hybrid's line below attention's, the two flat states distinct |
| 17 | copy accuracy against distance, five mixers | 275 | ok; legend outside on the right; the selective line lies on the chance line from 4 back, which is the point the prose makes |
| 18 | one token through 16 experts, top-2 (schematic) | 282 | First read: the input lines and the output curves met the chosen experts at the same bottom edge, the router's arrow ended in empty space, the drawn probabilities summed to 2.1, and the weight labels sat on the curves. Inputs now enter from above along a line under the bars, outputs leave below, bars rescaled to sum to 1 (0.31 and 0.24 renormalise to 0.56 and 0.44), labels beside the curves; reread ok |
| 18 | effective experts in layer 2 over training, three runs | 288 | First read: the legend's top edge touched the no-balancing curve near step 800. Legend moved to the bottom right; reread ok, the dip to 2 at step 25-50 and the climb to 9 visible |
| 18 | subject against expert heatmap, layer 2 | 293 | ok on the drawing; the caption said "the dark cell" and "most cells between 0.7 and 1.3" while the mathematics row has a second dark cell (expert 10, 1.75) and six light ones. Caption now gives the count, 88 of 96, and names all eight outliers, all in the mathematics row |
| 18 | loss against multiply-adds per token, five kinds | 295 | First read: "top-1" and "dense 256" printed over each other and "dense 2048" crossed the right frame. Per-point anchors from an anchor column in work.csv; reread ok |
| 19 | TinyLlama's config keys and the tensors they shape (schematic) | 307 | First read: "post_attention_layernorm" ran into the shape column, "no tensor" crossed the frame, and the key-value width was called k, which the chapter uses for top-k. Shape column moved right and the frame widened, "none", the width named g d_h; reread ok |
| 19 | parameters by component, four bars | 312 | ok; legend above the plot, the router's 0.03 and 0.16 per cent are slivers, said in the prose; norms left out and said so in the caption |
| 19 | where each decision is stated (table figure) | 313 | First build: 30 pt too wide. Footnote size, shorter cells ("key: SiLU; SwiGLU: code"); the caption sat on the bottom rule, 4 pt added; reread ok |
| 20 | A/A test: mean null gain of every triple of ten seeds, with the floor (histogram) | 320 | 120 triples in 13 bins, all left of the dashed floor at 0.0134; centre a little below zero, as the caption says; ok |
| 20 | Greedy procedure in the chapter's order: tried models with seed bars, kept model as a step line | 324 | First read: "+RMSNorm" and "+SwiGLU" tick labels ran into each other. Axis widened to 12.5 cm, labels in scriptsize with a space after the plus; reread ok, dots and step line match cumulative.csv |
| 20 | The decisions table (gain alone, in order, parameters, cache, decision) | 328 | First build 8.8 pt overfull: header "cache, bytes a token" and "grouped-query, 2 groups"; shortened to "cache" (unit in the caption) and "GQA, 2 groups"; reread ok, numbers match Output 20.12 |
| 21 | sparse mask at T = 40, w = 8, c = 2 (window band and summary-cell columns) | 340 | ok; band of 8 up to the diagonal, columns at 6-7, 14-15, 22-23, 30-31 starting 8 rows below their position, as the caption says |
| 21 | needle recall by distance back, four designs | 347 | First read: the legend sat on the window and sparse lines near 400 and the "a guess" label crossed them. Legend moved below the axis in one row, the label replaced by the caption's words; reread ok, full at 1 everywhere, others at 1 for the first two bins |
| 21 | far recall against step time; memory and time against T (log-log) | 347 | First read: "window" and "compressed" labels overlapped, "full" touched the frame, the legend touched the ms line. Per-point anchors from budget.csv, y axis to 1e5; reread ok, slopes 2 and 1 visible |
| 22 | masked window: text, input and target rows, fourteen tokens | 356 | First read: the row labels were clipped (outside the axis); clip=false, reread ok, [M] under the five masked tokens, targets only there, columns apart |
| 22 | fill accuracy against mask rate, at 15 % and at the training rate | 358 | ok; peak at 30 % for blanks at 15 % (0.189), the two lines cross near 90 %, legend below the axis |
| 22 | recall at 1 and 10 by embedding, and reranked | 364 | First read: "base model" and "encoder (first)" tick labels touched. Axis widened to 12 cm, labels wrapped at 1.5 cm; reread ok, reranked has no recall at 10 bar, as the caption says |
| 23 | mask states of one continuation through 8 passes (kept, written, masked again) | 376 | First read: legend entries touched each other. Column sep 0.5 cm; reread ok, 28/24/.../0 grey cells, pass 3 re-masks three earlier tokens, first pass keeps positions 0-3 |
| 23 | loss and distinct bigrams against passes, base model and real text lines | 382 | First read: the right panel's "base model" label crossed the curve between 1 and 2 passes. Label moved to the right end; reread ok. Base model and real-text lines nearly coincide, said in the caption |
| 23 | laptop seconds against loss, passes as point labels, base model square | 382 | First read: the "1" label touched the top frame; ymax 9.8, reread ok, 16 passes level with the base model in time |
| 24 | the 24 ids of one rendered conversation, twelve to a row, by role | 391 | First read: drawn as a scatter, the marks were dots and the labels sat on top of each other. Redrawn as a row of boxes sized to their text (pgfplotstable read in the tikzpicture); reread ok, 12 and 12, special grey, system orange, user blue, assistant green |
| 24 | accuracy under each template bug, seven bars | 396 | First read: the 0.996 label touched the top frame, two tick labels ran together (two begins, no begin) and the zeros printed as 0. ymax 1.18, narrower tick labels, zerofill; reread ok |
| 25 | nested intervals of the first four letters of abracadabra, row by row | 407 | First read ok: shaded letter becomes the next row, end numbers match s02's output (0.274242 to 0.281072 after four), dashed guides land on the next row's ends |
| 25 | bits per character on the held-out chapter: gzip, xz, bigram coder, small, base | 412 | First read: the 3.482 label touched the top frame; ymax 4.3, reread ok |
| 25 | per-domain loss of the two equal-score models | 415 | First read: the legend covered the specialist's biology bar (3.544). Legend moved above the axis; reread ok, biology 3.270 against 3.544, the specialist lower on the other five |
| 26 | exact match, parse rate and the pooled prediction of 400 line completions by target length | 433 | First read: legend entries centred in their cells; left-aligned, reread ok: parses above exact everywhere, prediction dashed near zero from 7 tokens, 0.551 and 0.095 at the ends |
| 26 | exact match of sums by digits: plain, padded and pairs, two seeds each for the last two | 436 | First read: legend centred; left-aligned, reread ok: padded seeds within eight points, pairs fall to 0.13-0.16 at two digits, plain under 0.1 |
| 26 | loss per token and per character, and the share that passes, for three small models | 440 | First read: the third legend entry drew a bar icon, and 1.98 touched 2.11. Line legend image and wider bar gap; reread ok, 0.305, 0.055 and 0.102 on the right axis |
| 27 | recall of birthplace, home, trade and birth year against occurrence count | 449 | First read: the legend inside the axis covered the birth-year line at 16 (0.367). Legend moved outside to the right; reread ok, years rising to 0.667, the three others at 1 from four or eight |
| 27 | confidence histograms, the 360 known people against the 120 strangers | 452 | Read ok: 141 known and 3 strangers in the top bin, similar shapes below 0.7, legend left-aligned clear of the bars |
| 27 | reliability diagram of the 480 birthplace questions | 454 | Read ok: every bin below 0.8 under the diagonal, the top two on it; legend clear |
| 27 | coverage against error, one point per threshold | 455 | First read: the labels 0.00 and 0.10 printed on one point, 0.20 crowded them, and the dashed 0.05 line struck 0.90. Labels from a column, above the curve for 0.1-0.8, below it for 0.9 and 0.95, none for 0.0 and 0.2; reread ok |
| 28 | schematic: one document of 512, its needle and question, and what each design reads | 470 | Read ok: needle at 33-42 and question at 505-512 on the document bar; window 448-512 with its two-block reach dotted to 384; seven sparse cells and the window; the state space shaded from left to right; retrieval's chunk over the needle and the last 64; tick labels clear of the rows |
| 28 | recall against document length, six designs and chance | 476 | Read ok: full 1, 1, 0.916; retrieval 0.800 to 0.607; sparse peaking at 512; window, state space, last 128 and chance on one another near 0.25, as the caption says; legend outside |
| 28 | recall at 512 against laptop seconds a step, four trained designs | 479 | First read: the label "full" clipped by the top border and "window" touching the sparse point. Labels from a column with an anchor each (full attention below left, sparse above, the others below); reread ok, all four labels clear of points and border |
