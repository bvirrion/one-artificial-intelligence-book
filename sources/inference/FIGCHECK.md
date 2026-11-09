# Book 10 figure check (each figure viewed at 130 dpi in the built PDF)

| Figure | Checked | Notes |
|---|---|---|
| fig:inf:anatomy-of-a-request:phases | 2026-11-07 | log y; legend right-middle clears both lines |
| fig:inf:anatomy-of-a-request:timeline | 2026-11-07 | prefill box first ended before the first tick (fixed: prefill now ends at the first stamp) |
| fig:inf:anatomy-of-a-request:meanlie | 2026-11-07 | const plot hid the last 400 ms jump (fixed: plain line); legend top-left clears data |
| fig:inf:anatomy-of-a-request:itl | 2026-11-07 | x range cut from 30 to 20 ms: the right third was empty |
| fig:inf:anatomy-of-a-request:layers | 2026-11-07 | ok |
| fig:inf:the-kv-cache:triangle | 2026-11-07 | ok |
| fig:inf:the-kv-cache:parity | 2026-11-07 | legend right-middle, between the two curves |
| fig:inf:the-kv-cache:speed | 2026-11-07 | ok |
| fig:inf:the-kv-cache:bytes | 2026-11-07 | legend covered the red line (fixed: legend outside, right); weights line added |
| fig:inf:quantisation:line | 2026-11-07 | first draft used max/8 as the symmetric step and levels from -0.5 for the asymmetric one, both wrong for the definitions (fixed: step 0.9/7, levels shifted so z = 5 falls on 0); label overlapped a tick (fixed) |
| fig:inf:quantisation:levels | 2026-11-07 | legend's white box hid the tops of the five middle bars (fixed: legend below the axis) |
| fig:inf:quantisation:parts | 2026-11-07 | ok |
| fig:inf:quantisation:formats | 2026-11-07 | scatter labels overlapped and one was clipped (fixed: two bar panels) |
| fig:inf:quantisation:bits | 2026-11-07 | caption said SMALL sits higher at every width; false at 8 bits per row and 3, 2 per tensor (fixed: "most widths") |
| fig:inf:pruning-and-sparsity:shapes | 2026-11-07 | the two titles ran into each other (fixed: each on two lines) |
| fig:inf:pruning-and-sparsity:heads | 2026-11-07 | ok |
| fig:inf:pruning-and-sparsity:csr | 2026-11-07 | ok; measured, recapture on a quiet machine in Phase C |
| fig:inf:pruning-and-sparsity:loss | 2026-11-07 | caption said retraining recovers "most at 30 and 50 %, much less at 70 %"; false: 74 % at 50, 69 % at 70, and at 30 % the tuned model equals the same-steps baseline (fixed) |
| fig:inf:architecture-search-and-efficient-design:flops | 2026-11-07 | ok; measured, recapture on a quiet machine in Phase C |
| fig:inf:architecture-search-and-efficient-design:ranks | 2026-11-07 | ok |
| fig:inf:architecture-search-and-efficient-design:supernet | 2026-11-07 | the feed-forward label ran over the DARTS edge's skip box and "256 hidden units" into its formula (fixed: label on three lines, the edge moved right) |
| fig:inf:architecture-search-and-efficient-design:pareto | 2026-11-07 | ok; measured, recapture on a quiet machine in Phase C |
| fig:inf:speculative-decoding:round | 2026-11-07 | ok |
| fig:inf:speculative-decoding:k | 2026-11-07 | the legend hid the speculation curve from k = 4 to 8 (fixed: legend at the lower right); measured, recapture on a quiet machine in Phase C |
| fig:inf:speculative-decoding:pays | 2026-11-07 | the legend hid the c = 0 curve (fixed: legend outside the axis); points measured, recapture in Phase C |
| fig:inf:speculative-decoding:hist | 2026-11-07 | two legend entries ran together (fixed: column gap) |
| fig:inf:structured-decoding:dfa | 2026-11-07 | the 0-to-2 edge label sat on the 1-to-2 edge and the 0-to-3 label on the token's red arrow; "doubled" states drew filled, not doubled (fixed: states re-placed, the 0-to-2 edge curved over state 1, caption says shaded) |
| fig:inf:structured-decoding:cost | 2026-11-07 | ok; measured, recapture on a quiet machine in Phase C |
| fig:inf:structured-decoding:pipeline | 2026-11-07 | arrow labels overlapped the boxes, then the boxes overlapped each other (fixed: method names inside the boxes, shorter names, NFA and DFA spelled out in the caption) |
| fig:inf:structured-decoding:valid | 2026-11-07 | ok; the mask-alone and no-constraint curves coincide at 0 for 33-40 tokens, which is the data |
| fig:inf:fast-model:path | 2026-11-07 | the "714 times" label sat on the dispatcher box (fixed: kernel box moved right, label raised) |
| fig:inf:fast-model:file | 2026-11-07 | ok; braces clear the boxes and each other |
| fig:inf:fast-model:rows | 2026-11-07 | xbar on a log axis grew bars from 1 leftwards, so values under 1 read as bars to the left (fixed: log origin x=infty, labels anchored west); measured, recapture on a quiet machine in Phase C |
| fig:inf:fast-model:frontier | 2026-11-07 | index labels overlapped on the BASE cluster (fixed: three series with marks and a legend in the empty middle band); measured |
| fig:inf:continuous-batching:steps | 2026-11-07 | legend covered the C++ points at 1-2 rows and the 32-64 points (fixed: short entries, top left; descriptions moved to the caption); log y ticks given as plain numbers; measured |
| fig:inf:continuous-batching:grid | 2026-11-07 | the 'next batch' label collided with the 'Continuous batching' title (fixed: label above the line) |
| fig:inf:continuous-batching:loops | 2026-11-07 | legend covered the closed-loop descent between 4 and 7 req/s (fixed: right middle); closed p99 at the lowest load includes the stall, explained in the caption; measured |
| fig:inf:continuous-batching:goodput | 2026-11-07 | legend covered the points at 30 req/s (fixed: two columns below the axis); measured |
| fig:inf:kv-memory:table | 2026-11-07 | position labels printed unevaluated `16 x i` and overflowed the boxes; the 'pool' label sat under an arrow (fixed: literal ranges, label left of the row) |
| fig:inf:kv-memory:blocksize | 2026-11-07 | legend covered the table curve at 16 (fixed: short entries, top left); exact |
| fig:inf:kv-memory:cow | 2026-11-07 | two brace labels collided and 'block 3 (copy)' overflowed its box (fixed: one brace, the copy named by the arrow's label) |
| fig:inf:kv-memory:hit | 2026-11-07 | the ceiling label crossed the curve (fixed: above the dashed line, ymax 72); exact |
| fig:inf:multimodal-inference:tokens | 2026-11-07 | log-log, four parallel lines, legend above clears data; exact |
| fig:inf:multimodal-inference:split | 2026-11-07 | stacked bars; the first bench measured prefix-cache hits (fixed: ids salted per run); measured |
| fig:inf:multimodal-inference:buffer | 2026-11-07 | legend touched the 10^2 tick label (fixed: legend raised); zero-miss points discarded on the log axis, said in the caption; exact |
| fig:inf:multimodal-inference:path | 2026-11-07 | schematic; labels clear of the arrows |
| fig:inf:on-device-inference:pages | 2026-11-07 | labels 'copied at load' and 'faulted in' overlapped the boxes (fixed: boxes moved right, labels shortened) |
| fig:inf:on-device-inference:load | 2026-11-07 | grouped bars; the map-warm load (0.05 ms) is invisible at this scale, which is the point; measured |
| fig:inf:on-device-inference:bits | 2026-11-07 | points labelled with their bits; legend above clears data; exact |
| fig:inf:on-device-inference:sustained | 2026-11-07 | step plot by window; the captured run moved with machine load (other agents); measured, recapture quietly |
| fig:inf:inference-kernels:share | 2026-11-07 | horizontal bars in token order; labels with one decimal (22 printed without one, fixed); measured |
| fig:inf:inference-kernels:flags | 2026-11-07 | tick labels fast-math and AVX2 by hand overlapped (fixed: two-line label); measured |
| fig:inf:inference-kernels:layout | 2026-11-07 | schematic drawn with four heads, caption says so; the head-major label hung left of the cells (fixed: placed right of the arrow) |
| fig:inf:inference-kernels:batch | 2026-11-07 | legend above clears data; two curves meet at 2; measured, threads with other programs running |
| fig:inf:the-economics-of-a-token:hardware | 2026-11-07 | two curves with marks, legend above clears data; flat where memory limits the batch; exact |
| fig:inf:the-economics-of-a-token:blended | 2026-11-07 | the chat and agent labels sat on the line (fixed: moved below it); even average dashed and labelled; exact |
| fig:inf:the-economics-of-a-token:tornado | 2026-11-07 | the low and high bars of one input were shifted into the next row by xbar's grouping (fixed: bar shift 0, both bars on their row's line); exact |
| fig:inf:the-economics-of-a-token:utilisation | 2026-11-07 | the autoscaled-fleet label ran into the second dashed line (fixed: two lines, lower); exact |
| fig:inf:verifying-correct-inference:tolerance | 2026-11-07 | log-axis bars started at 10^0 (pgfplots' log origin), so short bars pointed left (fixed: log origin x=infty); tolerance label placed in an empty row; exact |
| fig:inf:verifying-correct-inference:power | 2026-11-07 | legend above clears data; 90 % dashed; small steps from pooling, said in caption; exact |
| fig:inf:verifying-correct-inference:drift | 2026-11-07 | two series with marks, legend above; exact |
| fig:inf:project-compare-two-serving-designs:designs | 2026-11-07 | schematic; both designs' routes labelled, no overlap |
| fig:inf:project-compare-two-serving-designs:noise | 2026-11-07 | floor bands symmetric about zero, B's means with bootstrap bars; legend markers crowded the text (fixed: column sep); measured |
| fig:inf:project-compare-two-serving-designs:sweep | 2026-11-07 | two panels, y = x dashed in the first, zero line in the second; legend spacing widened; measured |
| fig:inf:project-compare-two-serving-designs:cost | 2026-11-07 | log axis printed 10^0 and 10^1 (fixed: fixed-point ticks 0.5-20); the first tick label carried the axis name (fixed: an x label); exact |
