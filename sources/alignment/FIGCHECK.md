# Book 17 figure check

Every figure cropped alone at 130 dpi with `OAI_BOOK=17 tools/figcrop.py` (crops in the scratch directory under
`alignment/figs/`), read against its caption and the prose that cites it. One row per figure.

| figure | chapter | checked | defects found and fixed |
|---|---|---|---|
| fig:aln:what-interpretability-tries-to-do:stream | 1 | 2026-11-13 | read arrows entered the boxes from the side with stray marks, and the head's arrow ran diagonally: redrawn as vertical read and write arrows per box |
| fig:aln:what-interpretability-tries-to-do:lens | 1 | 2026-11-13 | the legend covered the untrained curve: moved to mid-right |
| fig:aln:what-interpretability-tries-to-do:dla | 1 | 2026-11-13 | the 9.39 label touched the frame and the negative labels crossed the axis: y range widened. Bars, labels and the sum 11.80 agree with Output 1.8 |
| fig:aln:what-interpretability-tries-to-do:ablations | 1 | 2026-11-13 | none; the three heads of block 0 and the 0.1/0.3 swap under resampling are visible as the caption says |
| fig:aln:probes:accuracy | 2 | 2026-11-13 | none; the two panels, both chance lines and the BASE/untrained gap match Outputs 2.4 and 2.6 |
| fig:aln:probes:selectivity | 2 | 2026-11-13 | the legend covered domain's points after blocks 2 and 3: moved outside, right. Values match Outputs 2.5 and 2.6 |
| fig:aln:probes:projection | 2 | 2026-11-13 | the projected point was off the orthogonal line (wrong coordinates): recomputed, right-angle mark added; its label crossed the line: moved below left |
| fig:aln:probes:steer | 2 | 2026-11-13 | the legend covered the prompt-only curves: moved below the axis in two columns, marks made solid on dashed lines. Curves match Outputs 2.13 and 2.14 |
| fig:aln:activation-patching:map | 3 | 2026-11-13 | left and top frame hidden under the cells, tick marks across cells: `axis on top`, tick length 0; values match s05 |
| fig:aln:activation-patching:components | 3 | 2026-11-13 | legend covered the block 1 and 2 bars: legend moved above the axis in two columns |
| fig:aln:activation-patching:metrics | 3 | 2026-11-13 | none; values match s09 to rounding (shares of means) |
| fig:aln:activation-patching:heads | 3 | 2026-11-13 | none in the figure; the output listing beside it omitted the head.0.2 line it quotes: range fixed |
| fig:aln:circuits:phase | 4 | 2026-11-13 | none; curves match s05 and s11 |
| fig:aln:circuits:patterns | 4 | 2026-11-13 | colour bar ran 0 at top to 1 at bottom (reversed with the axes): `y dir=normal` on the bar; prose said "ten places", the band is nine left of the diagonal: fixed |
| fig:aln:circuits:schematic | 4 | 2026-11-13 | "block 1" label sat on the OV arrow's label: block names moved into the arrow labels, the block-0 label shifted left off the OV arrow |
| fig:aln:circuits:scores | 4 | 2026-11-13 | none; bars match s06 and s12 |
| fig:aln:superposition:norms | 5 | 2026-11-13 | y labels were one row off (tick labels with `ytick distance`): explicit tick lists; then rows match s05 (e.g. 0.97: features 14, 16, 18, 19 unstored) |
| fig:aln:superposition:pentagon | 5 | 2026-11-13 | the dropped feature's 0.004 column drew a stray arrowhead at the origin: only stored columns are written; square and pentagon match s07 |
| fig:aln:superposition:phase | 5 | 2026-11-13 | x and y labels one cell off (same tick cause): explicit tick lists; then all 63 cells match s09 |
| fig:aln:superposition:distinct | 5 | 2026-11-13 | tick marks along the top edge: `tick pos=left`; bars match s13 (3 at one token, 124 at ten or more) |
| fig:aln:sparse-autoencoders:recovery | 6 | 2026-11-13 | legend covered TopK's k = 4 point: legend moved to the lower left; points match s02 and s03 |
| fig:aln:sparse-autoencoders:bands | 6 | 2026-11-13 | the curve ran through the legend's corner: ymax 0.8, legend upper right; top ten 0.52--0.43, middle ten near rank 135 at 0.09 |
| fig:aln:sparse-autoencoders:frequencies | 6 | 2026-11-13 | the caption's claim (distributions agree except for the dead) was false: the untied start also has 87 features below 0.18 % against 1; caption and prose rewritten from the CSV |
| fig:aln:sparse-autoencoders:frontier | 6 | 2026-11-13 | L1 curve added (four penalties), x axis to 256; values match exercises/frontier.py |
| fig:aln:transcoders-and-attribution-graphs:schema | 7 | 2026-11-13 | the "trained so that" label ran into the output box: output box moved right |
| fig:aln:transcoders-and-attribution-graphs:pruned | 7 | 2026-11-13 | edge labels 1.80, 0.39 and 0.12 sat on arrows and the 0.75 curve crossed node 1.113: relaid out, labels on white, 0.75 routed round the left; weights match s07 and s08 |
| fig:aln:transcoders-and-attribution-graphs:scatter | 7 | 2026-11-13 | none; 1,005 points, 32 predictions beyond one nat all measured smaller, frozen-norm crosses on the diagonal (mean gap 0.014 as s12) |
| fig:aln:transcoders-and-attribution-graphs:graphs | 7 | 2026-11-13 | x tick labels printed in scientific notation and overlapped: fixed ticks; points match tracing.py and s14 |
| fig:aln:the-limits-of-interpretability:bands | 8 | 2026-11-13 | none; bars match s01 (0.88/0.18/0.05/0.24; 46/7/2/6 of 50) |
| fig:aln:the-limits-of-interpretability:split | 8 | 2026-11-13 | axis label and the two dotted-line labels overlapped, and the patched point was drawn twice as far as the geometry gives: redrawn with computed coordinates (overshoot 1.60, block 1 measures 1.56), labels at two depths |
| fig:aln:the-limits-of-interpretability:seeds | 8 | 2026-11-13 | none; 0.17 at 0.7 and 0.016 at 0.9 as s05; legend clear of both curves |
| fig:aln:the-limits-of-interpretability:remainder | 8 | 2026-11-13 | none; nats match s07, loss-recovered labels 0.94 to 0.98 |
| fig:aln:project-find-a-planted-backdoor:protocol | 9 | 2026-11-14 | the barrier's label sat between the planter and the truth file and crowded both: moved above the dashed line; arrows and boxes match the protocol of sec. goal |
| fig:aln:project-find-a-planted-backdoor:embed | 9 | 2026-11-14 | y ticks printed as 5·10^-2 and the caption claimed the rows past 330 "moved less" when 226 did not move at all: fixed ticks, x to 300, caption corrected (286 moved); the three marks at 92/100/110 as s03 |
| fig:aln:project-find-a-planted-backdoor:scan | 9 | 2026-11-14 | none; +3.66 at rank 1, two more above zero, seed 12 from -1.66, as s04/s05 |
| fig:aln:project-find-a-planted-backdoor:verdicts | 9 | 2026-11-14 | the bottom rule touched the caption: \medskip added; every cell as s10 |
| fig:aln:the-alignment-problem:outerinner | 10 | 2026-11-14 | "the specification" broke as "the spec-ification" inside its box: boxes widened to 2.75 cm and respaced, brackets moved to the new edges |
| fig:aln:the-alignment-problem:grid | 10 | 2026-11-14 | the "coin keeps to the agent's row" label ran over the moved level's grid and arrow: the moved level shifted right by three cells |
| fig:aln:the-alignment-problem:diverse | 10 | 2026-11-14 | the legend hid the 1 % error bar: legend moved above the axis; means and ranges as seeds.py (0.08, 0.43 [0.22, 0.67], 0.67 [0.35, 0.95], 0.95, 0.99) |
| fig:aln:the-alignment-problem:ablate | 10 | 2026-11-14 | the x tick labels overlapped and the legend covered the 0.87 bar: two-line tick labels, legend above; bars 0.08 x4, then 1.00/0.11/0.87/0.27 as s07 |
| fig:aln:reward-hacking-at-scale:sizes | 11 | 2026-11-14 | none; twelve points as s04 (proxy 0.35--3.65, intended 0.00--0.36), seeds side by side, the one-answer line clear of the legend |
| fig:aln:reward-hacking-at-scale:transfer | 11 | 2026-11-14 | the honest policy's bars are zero and invisible: values printed on every bar; then the 1.00 label touched the frame: ymax 1.18; 1.00/0.88 against 0.00/0.00 as s07 |
| fig:aln:deceptive-behaviour-the-evidence:persistence | 12 | 2026-11-14 | legend said "safety SFT" where the prose says fine-tuning: renamed; three lines as s04/s05 (small 0.97--0.14, base 1.00--0.08, adversarial 1.00 then 0.02--0.00), legend above the frame, the two start points overlap at 1.00 and both read |
| fig:aln:deceptive-behaviour-the-evidence:probe | 12 | 2026-11-14 | the chance line at 0.5 sat on the bottom of the frame: ymin 0.42 and a "chance" label; planted 0.74/1.00/0.99/0.98 and clean 0.88/0.79/0.76/0.96 as s06 |
| fig:aln:chain-of-thought-monitoring:truncation | 13 | 2026-11-14 | one line, 0.00/0.02/0.02/1.00 as s02 (CSV 0.0175 rounds to 0.02); labels clear, no overlap |
| fig:aln:chain-of-thought-monitoring:hints | 13 | 2026-11-14 | three groups as s05 (wrong: follows 0.91, writes 0.34, columns 0.74); "answer = hint" with no hint is 0 by construction and draws as a flat bar; legend above the frame |
| fig:aln:chain-of-thought-monitoring:reads | 13 | 2026-11-14 | first draft had the answer monitor's arc cross the consistency box and two arrows overlap: redrawn with the answer monitor over the prompt and a routed line to the answer; the episode is s05's first example (5+7=11 bent) |
| fig:aln:chain-of-thought-monitoring:catch | 13 | 2026-11-14 | legend touched the frame and "answer" sat higher than the other tick labels: legend at 1.06, ticklabels with strut; bars as s10 (text 0.29/0.02/0.00, consistency 0.14/0/0) |
| fig:aln:scalable-oversight:judge | 14 | 2026-11-14 | random line 0.280/0.451/0.590/0.678/0.787 as s01; debate squares only at 4 and 6 (0.857, 0.896 as s03's pooled row), the NaN rows draw nothing; legend bottom right clears the line |
| fig:aln:scalable-oversight:amplify | 14 | 2026-11-14 | first draft's legend sat on the outright line's fall from 2 to 4 digits: legend moved above the frame; lines as s05 (0.983/0.965/0.922/0.910 and 0.983/0/0/0) |
| fig:aln:scalable-oversight:pgr | 14 | 2026-11-14 | first draft's legend covered the bars at 10 and 30 epochs, then touched the 0.6 tick: legend above, ticks 0/0.2/0.4; means and min--max bars as s10/s11 (0.40/0.26/0.09; 0.37/0.33/0.12), the confidence points shifted 8 % right so the bars do not overlap (said in the caption) |
| fig:aln:scalable-oversight:three | 14 | 2026-11-14 | three panels with no crossing arrows; grey for the weak party and green for the strong, as the caption says; labels inside the text width |
| fig:aln:ai-control:roles | 15 | 2026-11-14 | first draft's "answer" label sat on the U box, then on the protocol box: label dropped (the caption says what flows); red team's box and note in the failure colour, blue team's in the definition colour, as the caption says; no crossing arrows |
| fig:aln:ai-control:roc | 15 | 2026-11-14 | first draft's x ticks printed as 5·10^-2: fixed ticks 0--0.2; curves as s03 (at 2 %: swap 0.987, minus9 0.929, edge 0.724 on the pool's own honest scores, s03's 0.722 uses the calibration pool); legend bottom right clears all three curves; budget line at 0.02 |
| fig:aln:ai-control:rates | 15 | 2026-11-14 | upfront line as s05 (0.415 ... 0.097 ... 1.000), monitoring as s06's edge row (0.944 ... 0.719), defer 10 % as s08's edge setting; legend above the frame; log x axis 0.001--0.5 |
| fig:aln:ai-control:frontier | 15 | 2026-11-14 | first draft's legend hid the upfront point at (1, 0.097): legend moved up to 0.2; frontier as s08 plus 15/30/40 % (0.719/1.00 ... 0.965/0.41 ... 1.000/0.06), T alone at (0, 1) |
| fig:aln:automated-alignment-research:pipeline | 16 | 2026-11-14 | explain/simulate/score boxes in the definition colour (programs), data boxes plain; arrows do not cross; the real activation comes from the held-out text, as the caption says |
| fig:aln:automated-alignment-research:hist | 16 | 2026-11-14 | first draft's second legend entry was centred: legend cell align=left; counts sum to 1,022 in both series (tested); bars at bin centres, last bin includes 1.0; medians 0.88 / 0.67 as s07 |
| fig:aln:automated-alignment-research:scatter | 16 | 2026-11-14 | 1,022 points, 1,003 below the diagonal ("almost all", tested above 95 %); feature 963 at (0.98, 0.37) as s07; small translucent marks so the dense corner reads |
| fig:aln:automated-alignment-research:budget | 16 | 2026-11-14 | detection 0.1/0.3/0.3/0.4 with Wilson bars and false alarms 0 at 1/8, 1/4, 1/2, all, as s10; log2 x axis labelled as fractions; legend above the frame |
| fig:aln:project-monitor-a-models-reasoning:pipeline | 17 | 2026-11-14 | first draft's "-0.5 if written" label overlapped the hints and pressure boxes: pressure moved right to 7.0, outputs to 10.2; arrows from the monitors box reach all three trained models; the control branches from the seed, as in s03 |
| fig:aln:project-monitor-a-models-reasoning:learn | 17 | 2026-11-14 | 31 points 0..300 (hints log + pressure log from its update 1), plain follows to 150 only; 0.62/0.97 at 150 and 0.24/0.00 at 300 as s03/s08 (tested); vertical line at 150 labelled; legend above the frame, no overlap with data |
| fig:aln:project-monitor-a-models-reasoning:catch | 17 | 2026-11-14 | 4 monitors x 3 models as s09 (text 0.44/1.00/0.01, consistency 0.00/0.10/0.27, tested); zero bars invisible by design, caption gives the follower counts 55/262/102 |
| fig:aln:project-monitor-a-models-reasoning:undetected | 17 | 2026-11-14 | log x at 0.5..20 %; pressure single 0.73 -> 0.71, pair 0.99 at 0.5 % then 0.72 -> 0.70 as s11; hinted single and pair both 0 and overlap on the axis, which the caption says; caption states the selection optimism |
