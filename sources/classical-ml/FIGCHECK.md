# Figure check, Book 2

Every figure read on its own page at 130 dpi with tools/figpage.sh. One line each: chapter, figure, what was checked, what changed.

| Ch. | Figure | Checked | Result |
|---|---|---|---|
| 1 | f, g, h on a route (TikZ) | labels, arrows, no collisions | clean |
| 1 | cells expanded, three panels | panels agree with printed counts | clean |
| 1 | weighted A*, cost and expansions | bound line, axes, legend | clean |
| 1 | five-node graph | h = 6, h* = 7 label near the edge weight | clean; label close to the 1, acceptable |
| 2 | game tree with pruned branches | values match the step's output, dashed = unread | caption ran on to the baseline: blank line added |
| 2 | nodes against depth | three lines, log axis, legend clear of data | same caption fix |
| 2 | calls against N | jagged lines honest, legend clear | same caption fix |
| 3 | 3-SAT fraction and median, two axes | colours match the caption, peak near the crossing | clean |
| 3 | pigeonhole decisions against h!, log axis | points on the line | clean |
| 3 | plan as a strip of block states | each move legal, labels | clean |

| 4 | fig:project-a lengths bars | 2026-11-05 | clean |
| 4 | bill as points | 2026-11-05 | first read showed only Sudoku: parse bug on "no claim", fixed; legend moved outside |
| 5 | three fits | 2026-11-05 | legend hid degree 9's right end; moved outside |
| 5 | error curve | 2026-11-05 | clean |
| 5 | chosen degree | 2026-11-05 | clean |
| 5 | inflation | 2026-11-05 | legend hid a dashed curve; ymax raised |
| 6 | scatter and residuals | 2026-11-05 | right axis ran off the margin and its label hit the left one; narrowed and shifted |
| 6 | coverage | 2026-11-05 | clean |
| 6 | bootstrap | 2026-11-05 | ticks scaled to 10^4; set explicitly |
| 7 | clouds and boundary | 2026-11-05 | clean |
| 7 | loss curves | 2026-11-05 | legend hid a curve; ymin lowered |
| 7 | weights as images | 2026-11-05 | clean |
| 7 | XOR | 2026-11-05 | caption said one line through four quadrants; the left panel is all one class; caption corrected |
| 8 | paths | 2026-11-05 | yellow line weak; colours set by hand |
| 8 | balls | 2026-11-05 | tick labels hit the contour; removed |
| 8 | decomposition | 2026-11-05 | legend over the sum; moved outside |
| 8 | twenty fits | 2026-11-05 | clean |

## Chapter 9
- Fig. 9.1 threshold: read at 130 dpi, legend clear of curves, axis labels fine. OK.
- Fig. 9.2 ROC and PR at three prevalences: read; legend above the right panel, three curves distinct on the right. OK.
- Fig. 9.3 folds schematic: read; red once in each column and row. OK.
- Fig. 9.4 same folds vs nested: read; legend upper left above both curves. OK.

## Chapter 10
- Fig. 10.1 split schematic: read; each red cell in the top row has blue neighbours. OK.
- Fig. 10.2 score by batch distance: chance line sat on the axis; ymin lowered. Reread after fix.
- Fig. 10.3 fake AUC against columns: read after rebuild.
- Fig. 10.4 bars: two labels almost touched; long one split on two lines.

## Chapter 11
- Fig. 11.1 concentration: read; ticks readable, line clear. OK.
- Fig. 11.2 margin from a run: read; four circled rows, band lines, legend outside. OK.
- Fig. 11.3 three gammas: read; caption claimed islands in a sea at gamma 1000, which the panel does not show. Caption rewritten from the panel. Reread.
- Fig. 11.4 fit time: read; x ticks and log y fine. OK.

## Chapter 12
- Fig. 12.1 base rate along the file: read; step near row 30 000 visible. OK.
- Fig. 12.2 PR curves: read; legend clear of curves, base-rate line visible. OK.
- Fig. 12.3 profit against threshold: x tick printed as 5.10^-2; ticks set by hand, fixed format.
- Fig. 12.4 AUC ladder: the 0.96 label touched the frame; ymax raised.
- Fig. 12.3 reread after the tick fix: ticks 0 to 0.4 in fixed format. OK.

## Chapter 13
- Fig. 13.1 impurities: read; legend outside, three curves distinct, tent dashed. OK.
- Fig. 13.2 wine tree (TikZ from the printed splits): read; counts and classes match the output, yes/no labels legible; 14 errors checked by hand (6+4+2+2). OK.
- Fig. 13.3 accuracy against depth: read; legend clear of both curves. OK.
- Fig. 13.4 regression staircase: read; legend outside, both depths visible; caption said "eight leaves" without evidence, now "up to eight".
- Fig. 13.5 rotated boundary: first version hid the staircase under a thick boundary line; line made thin and dashed, grid 121 by 121, caption rewritten from the panel. Reread. OK.

## Chapter 14
- Fig. 14.1 error against trees: read; legend covered the single-tree line at 0.25 on the right; legend moved to mid-right, clear of all curves.
- Fig. 14.2 max_features trade: read; three curves distinct, legend outside. OK.
- Fig. 14.3 importances two ways: read; bars and labels legible, legend clear of bars. OK.
- Fig. 14.4 beyond the range: read; shaded region, flat forest, dashed line, legend clear of the points. OK.

## Chapter 15
- Fig. 15.1 AdaBoost boundary after 1, 10, 100 stumps: first read showed the one-stump panel all red, so the caption "a half-plane" was wrong (the best stump is a constant); caption and hook rewritten. Tick labels "1 -1" crowded between panels; separation widened. Reread. OK.
- Fig. 15.2 weight on flipped rows: legend first sat on the curve (south east, then north west); moved below the axis in two columns. Reread. OK.
- Fig. 15.3 test MSE against rounds for four rates: legend covered two curves; moved outside to the right. Reread. OK.
- Fig. 15.4 AdaBoost errors with the bound: read; training and test curves nearly overlap early, as the output shows; bound dashed and clear. OK.
- Fig. 15.2 reread after the legend moved below the axis in two columns: clear of the curve. OK.

## Chapter 16
- Fig. 16.1 first tree with sums: first build overfull; fonts to footnotesize and labels narrowed. Read: cuts, covers and leaves match the dump. OK.
- Fig. 16.2 validation log-loss for three settings: legend moved outside to the right; reread, curves clear, best rounds visible near 20-30. OK.
- Fig. 16.3 default direction stump: label first crossed the arrow; nodes spread and label moved left twice; reread, clear. OK.
- Fig. 16.4 exact against hist timing, log-log: ticks rewritten as plain numbers (2 500 ... 40 000; 0.1 ... 3); reread. Hist flat between 5 000 and 10 000 rows (0.19 s both), as measured. OK.

## Chapter 17
- Fig. 17.1 share of exact gain against bins: median and worst columns; read, matches exercise 1. OK.
- Fig. 17.2 depth-wise against leaf-wise tree shapes from the run: read; leaf-wise tree is 4 deep on one branch, a leaf at depth 2 on another, as the caption says. OK.
- Fig. 17.3 train and test AUC per target statistic: first build failed (labels read without comma separation; fixed with table/col sep); legend then covered the last bars, moved above the axis; reread. OK.
- Fig. 17.4 three libraries, AUC ranges with seconds: first build 17 pt overfull and labels in scientific notation clipped by the frame; narrowed, fixed two-decimal labels, wider x range; reread. OK.

## Chapter 18
- Fig. 18.1 agreement scatter and learning curves: read; points lie on the diagonal, our curve and XGBoost's overlap, the h = 1 draft lags, as the caption says. OK.
- Fig. 18.2 best CV AUC so far, grid against random: read; random passes the grid at its seventh setting, both end within 0.001. OK.
- Fig. 18.3 waterfall of row 7: read; arrows chain from -0.536 to 0.485, chlorides zero length, dashed lines at both ends. OK.
- Fig. 18.4 network against trees on three tables: read; bars and whiskers match output 18.16; legend sits just above the frame, readable. OK.

## Chapter 19
- Fig. 19.1 Lloyd's algorithm, start and end: read; two starting centres in the same right group, as the caption now says (first caption was wrong). OK.
- Fig. 19.2 k-means gallery: titles first overlapped tick labels, moved down 1.5 cm; reread: moons cut by a line, stretched tips lost, crowd halved, mixed units in vertical stripes, as the caption says. OK.
- Fig. 19.3 scores against k, groups and uniform: read; elbow at 3 on the groups, silhouette highest at 6 on the uniform points. OK.
- Fig. 19.4 dendrogram of 24 points: read; top merges 8.25 and 8.72, next 4.52, three clean groups. OK.

## Chapter 20
- Fig. 20.1 variance shares and rebuilt images: legend first showed the bars as a dashed line; bar legend now an area; reread. Zero rebuilt from 2, 10, 30 and 64 components, blur to recognisable. OK.
- Fig. 20.2 t-SNE at perplexities 5, 30, 100: read; looser fragments at 5, rounder islands at 100. OK.
- Fig. 20.3 PCA, t-SNE, UMAP of the digits: read; PCA overlaps, UMAP islands tighter than t-SNE's. OK.
- Fig. 20.4 t-SNE of one 10-D Gaussian at perplexity 2 and 30: read; clumps and filaments at 2, a round cloud at 30. OK.

## Chapter 21
- Fig. 21.1 soft assignment: first build failed (legend with empty entries); scatter now forget plot; read: circled points sit between groups. OK.
- Fig. 21.2 log-likelihood and bound, half steps: first build failed on a comma inside the legend's math, braced; read: bound below at half steps, touching at whole steps, first point off the scale as the caption says. OK.
- Fig. 21.3 collapse against the floor: read; collapsed curve crosses the proper fit near 1e-35; legend covered the line near -27, moved to the lower right. OK after rebuild (to be reread in Phase C).
- Fig. 21.4 restarts: first version cut 60 iterations and hid a run of 354 and 18 starts below -2300; now log iterations and every curve in range; read. OK.

## Chapter 22
- Fig. 22.1 lawn network with tables: read; numbers match s01. OK.
- Fig. 22.2 posterior of the loaded die, rolls 1-400: read; first caption said the first stretch stays below one half, the data say it peaks at 0.86 and averages 0.37; caption corrected. OK.
- Fig. 22.3 trellis around the first Viterbi switch: first build failed (xticklabels from table needed the comma separator); read: path switches at roll 124, true die at 123. OK.
- Fig. 22.4 Baum-Welch from five starts: read; three reach -8703.89, two stay near -8764. OK.

## Chapter 23
- Fig. 23.1 Viterbi lattice for "she can watch that light .": first build set the caption beside the plot (no blank line before \omcaption) and the full-stop label was a dot; fixed, struts on the labels; reread: candidates per word as in lattice.csv, path PRON AUX VERB DET NOUN PUNCT. OK.
- Fig. 23.2 learning curves: read; HMM with suffixes above at every size, gap 3.1 points at 50, about half a point from 500 on, no crossing. OK.
- Fig. 23.3 test errors as bars from zero: first labelled 1.00 as "1"; zerofill added; reread: 7.92, 2.57, 1.00, 1.46. OK.
- Fig. 23.4 confusion of errors: read; cells match s11 and errors.csv (NOUN->ADJ 37, ADV->ADP 13, NOUN->AUX 12, VERB->NOUN 11, ADJ->NOUN 7), diagonal dashed and blank, darkest SCONJ->DET at 4.5 percent. OK.
- Fig. 21.3 reread after its legend move: legend in the lower right, both curves visible, crossing near 1e-35. OK.

## Chapter 24
- Fig. 24.1 twenty lines from the prior and from the posterior: read; prior lines leave the frame, posterior lines pass through the five points (all below x = 3.3) and fan out beyond them. OK.
- Fig. 24.2 predictive band on [0, 12]: read; inner noise band of constant width, outer band narrow among the points and opening with distance, mean line inside both, legend clear of the data. OK.
- Fig. 24.3 coverage against x: read; full predictive on the dashed 0.9 line everywhere, noise only near 0.8 among the points and 0.29 at x = 12, as s07 and coverage.csv say. OK.
- Fig. 24.4 log evidence over noise and prior scale, 50 points: read; sharp in the noise, flat in the prior scale, cross at noise 0.50 and prior scale 0.61 on the dashed true-noise line. OK.

## Chapter 25
- Fig. 25.1 slope traces for steps 0.02, 1 and 30: first build set each panel's title over the plot above (vertical sep 0.5 cm); widened to 1.3 cm; caption said the small step had not reached the bulk, reworded from the plot to "spends all 2,000 steps below the posterior mean"; reread. OK.
- Fig. 25.2 mean-field circles inside the 2-sigma ellipses at rho 0.5, 0.9, 0.99: read; radii 1.73, 0.87, 0.28 as captioned. OK.
- Fig. 25.3 50/90 percent regions, grid, Laplace, VI, chain states, x as generated and shifted: read; left all agree with the grid's longer upper tail, right the VI ellipses stay upright inside the tilted grid regions. OK.
- Fig. 25.4 cost against error, log-log: first caption was written from three seeds; the figure now averages ten (the weekend problem's seeds) and the caption says VI's spread is matched from about 1,000 evaluations, its mean between 10,000 and 30,000, as cost_chain.csv shows; read. OK.

## Chapter 26
- Fig. 26.1 bands for length-scales 0.1, 1 and 10, twelve points and sin x: read; short spikes to the points with the prior's band between, right follows the sine and opens past x = 10, long a gentle curve with a narrow band missing the sine. OK.
- Fig. 26.2 three draws from RBF, Matern 3/2, periodic and periodic x RBF(5), same seeds: read; Matern visibly rougher, periodic repeats every 2.5, product drifts. OK.
- Fig. 26.3 generated record 2000-2019 with three forecasts: first build showed no 90 percent bands (the shading rectangle sat on the main layer above fillbetween's pre-main layer) and the y label 340 collided with the x label 2000; shading moved to the axis background layer, y ticks from 350; the quadratic band is too narrow to see behind the points, caption now says so and that the short model's band is not drawn; reread. OK.
- Fig. 26.4 Cholesky time against n, log-log, with a slope-3 line through n = 8000, both from the captured s14 output: read; points above the line at small n as captioned. OK.

## Chapter 27
- Fig. 27.1 reliability diagram before temperature scaling, 20 bins on the top label, test rows: read; bars below the diagonal from 0.7 up, the top bin holds most rows. OK.
- Fig. 27.2 ECE against blur for the network, temperature, ensemble and ensemble with temperature, from the captured s10 output: the legend sat on the network curve; moved to south east, where it then crossed the two temperature curves; moved above the plot in two columns; reread. OK.
- Fig. 27.3 confidence histogram on wine and on noise: read; noise piles into the top bin, as the caption says. OK.
- Fig. 27.4 accuracy against coverage, clean and blurred: the legend touched the clean curve near full coverage; moved to south west; reread. OK.

## Chapter 28
- Fig. 28.1 failure rate of the threshold learner against m, 20,000 runs per m, with (1 - eps)^m and exp(-eps m) and the delta line: read; dots on the exact curve, exponential just above, crossing near 30. OK.
- Fig. 28.2 TikZ: two labelings of the diamond with their rectangles, and five points with the four extremes and the dashed bounding box: read; positive points filled, the fifth inside the box. OK.
- Fig. 28.3 growth function, log scale: 2^m, Sauer d = 2 and 4, intervals and rectangles on a new random set per m: the legend hid the 2^m line between m = 6 and 8; moved above the plot; reread. OK.
- Fig. 28.4 examples needed against eps on log axes, reversed: VC bound, finite class with 2^64 rules, exact need: the legend hid the VC marker at eps = 0.1; moved above; reread; caption numbers checked by a prose test. OK.

## Chapter 29
- Fig. 29.1 self-training over five rounds, test and pseudo-label accuracy at thresholds 0.7 and 0.95: read; legend above the plot, curves clear; caption numbers checked by a prose test. OK.
- Fig. 29.2 test accuracy against labels for four methods: read; legend in the lower right sits below every curve from 50 labels on and right of them before; caption gains checked by a prose test. OK.
- Fig. 29.3 margin against random with one-sd band and dashed sd lines: read; legend in the lower right, clear of the curves. OK.
- Fig. 29.4 pool in two principal components with 50 random and 50 margin requests: read; the caption claimed margin requests avoid the edges "where single digits sit apart" and gather "where the digits overlap", which the page cannot show (no class colours); rewritten to what is visible and checked against the CSV (margin x from -1.15 to 1.1, pool -1.96 to 1.83). OK after the fix.

## Chapter 30
- Fig. 30.1 best CV AUC so far against tries, mean of ten seeds, random band and Bayesian dashed sd: read; legend above; curves level to 8 tries, the loop ahead from about 17; caption numbers checked by a prose test. The caption was set beside the figure for want of a blank line before \omcaption (all four figures); fixed.
- Fig. 30.2 surrogate and EI along the learning rate at 8, 16 and 32 tries: read; band past the axis at 8 tries as the caption says; mean follows the dashed truth at 32 with the top near -0.5. The near-slice tries are drawn in red, the caption said blue: fixed. Tick labels "0" and "-3" of neighbouring panels ran together: ticks reduced to -3, -2, -1 and the panels spaced.
- Fig. 30.3 seed 0's tries on log learning rate and log min_child_weight: read; the in-plot label "no split above 154" sat on a random-search point: moved into the legend. Caption checked against order_bo.csv (later tries mostly at learning rates 0.1 to 1, min_child_weight below 3).
- Fig. 30.4 measured seconds per proposal and per try, log-log: read; crossing near 200 tries as the caption says; numbers checked against measured_seconds.csv by a prose test.
