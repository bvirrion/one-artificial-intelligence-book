# Book 1: figure check log

Each figure read alone on its page at 130 dpi, for collisions and for correctness.

| Ch. | Figure | Page read | Result |
|---|---|---|---|
| 1 | number line, p = 3 | yes | clean; values recomputed from the format (4 per stretch, gap doubles) |
| 1 | gap against magnitude | yes | clean after narrowing the axis so that the steps show; slope 1, 2^29 between the staircases |
| 1 | error of the running sum | yes | clean; floor statement corrected to the chart, dips explained as sign changes |
| 2 | projection schematic | yes | clean; shadow (3,0), remainder (0,1), right angle at (3,0) checked against s07 |
| 2 | norm against count | yes | clean; 1 998 points, 2 zero rows left out as captioned |
| 2 | random cosines | yes | clean; bars on centres; peak height 0.29 agrees with bin 0.025 and spread 0.032 |
| 3 | F and grid, four panels | yes | clean; columns match s04 reading; shear and rotation checked against the matrices |
| 3 | mystery map | yes | clean; labels clear of letter; columns equal printed M |
| 3 | pixels forward/backward | yes | axis box lines removed after first read; holes visibly red; attribution in caption |
| 4 | two orders of shear and rotation | yes | clean |
| 4 | broadcasting schematic | yes | left and right apart after moving the right part; shapes equal s09's table |
| 4 | true and buggy losses | yes | clean; curves touch at slope 0 as the output prints |
| 5 | projection on a plane | yes | plane label moved inside the plane after first read |
| 5 | fit and vertical residuals | yes | clean |
| 5 | with and without intercept | yes | caption corrected after first read: the line through the origin lies below the points on the left |
| 6 | directions over steps | yes | y label shortened after first read; six curves reach 0 |
| 6 | error against step, two matrices | yes | legend moved off the data after first read; caption's rounding-floor remark removed as untrue on this range |
| 6 | three quadratic forms | yes | clean; semidefinite lines parallel to the null direction; hyperbolas on both sides |
| 7 | three stages of the circle | yes | axes end at the ellipse axes, four panels same scale |
| 7 | singular values of the table | yes | log axis, no gap, as the caption says |
| 7 | amplification against condition number | yes | ticks thinned after first look; legend clear of the lines |
| 8 | which axes meet | yes | schematic: j summed, b kept, i and k pass through |
| 8 | multiplications by plan | yes | tick labels fixed after first read (2.5e5 printed in a different form) |
| 8 | crop and patches | yes | patches in index order; gaps white |
| 9 | picture at ranks 1, 5, 20, 50 and original | yes | streaks at rank 1, temple clear by rank 20 |
| 9 | PSNR against bytes | yes | SVD points past the original's size removed after first read |
| 9 | eight-page web with ranks | yes | arrow from page 7 rerouted after first read: it crossed page 4 |
| 9 | steps against damping | yes | clean |
| 10 | secants closing on a tangent | yes | clean |
| 10 | V curve with rules of thumb | yes | axis reversed so h shrinks to the right |
| 10 | |x| and the two reported lines | yes | clean |
| 11 | error of the additive rule against step | yes | range extended after reading: the rounding floor the caption names was off the chart |
| 11 | slope against angle, cosine | yes | clean |
| 11 | level curves with gradient arrows | yes | clean; equal axes, so right angles look right |
| 12 | computation graph with values and backward slopes (pilot; read at Phase C) | yes | clean |
| 12 | two paths from w to L with local derivatives (pilot; read at Phase C) | yes | clean |
| 12 | node visits against inputs, three methods (pilot; read at Phase C) | yes | clean |
| 13 | chain from both ends | yes | clean |
| 13 | operations by depth | yes | legend sat on the lower line; moved to top left |
| 14 | Taylor approximations and error slopes | yes | clean |
| 14 | level curves at minimum, maximum and saddle | yes | eigenvalue labels sat on curves; moved outside with a white fill |
| 14 | x against step in five regimes | yes | tick labels of neighbouring panels ran together; panels spaced |
| 15 | generated data with the fit, sixty years and five | yes | right panel's y-range was 348-372 while the data run 337-350: fixed to 334-352, re-read |
| 15 | loss against step, right and flipped sign | yes | clean |
| 15 | broken run: amplitude and phase against step | yes | phase panel's label crowded the left panel: panels spaced |
| 15 | residuals and the held-out years | yes | clean |
| 16 | error of a simulated probability against rows | yes | clean |
| 16 | birthday curve, exact and simulated | yes | clean |
| 16 | conditioning as a shrinking space | yes | clean; sum-7 cells checked against the dice |
| 17 | mass function of two dice | yes | y ticks printed 5e-2 in scientific form: fixed notation |
| 17 | four families | yes | same tick form: fixed |
| 17 | running means, light and heavy tail | yes | legend sat on the heavy-tail spikes: moved below the plot |
| 18 | standard normal density over a small sample's histogram | yes | ybar legend drawn as a line: `area legend` |
| 18 | three covariances: samples, ellipses, eigenvectors | yes | clean |
| 18 | conditioning: slice means against the conditional line | yes | clean |
| 18 | norm of a standard Gaussian vector at four dimensions | yes | caption rewritten after reading the page |
| 19 | a thousand people at the expected counts | yes | clean |
| 19 | posterior against base rate, one and two tests | yes | clean |
| 19 | posterior on a coin as flips come in | yes | "no flips" and "1 flip" were two close greys: first dashed |
| 19 | two priors on the same flips | yes | clean |
| 20 | error of a mean against N, log-log | yes | clean |
| 20 | running means, Gaussian and Cauchy | yes | clean |
| 20 | standardised sums of exponentials, four panels | yes | n = 1 bars cut at 0.6: y-range raised to 0.92 |
| 20 | narrow proposal against target, and its weights | yes | legend crowded the proposal's peak: y-range raised |
| 21 | likelihood of the bias at 10, 100, 1 000 flips | yes | 0 and 0.4 tick labels collided: 0.4 dropped |
| 21 | exact coverage of the 1.96 and t intervals against n | yes | clean |
| 21 | a hundred t intervals, misses in red | yes | range cut one interval: widened to 2.8--7.2 |
| 21 | bootstrap distributions of the mean and the maximum | yes | clean |
| 22 | the filter as a pipeline (TikZ) | yes | clean |
| 22 | accuracy, flagged-and-right and caught against alpha | yes | legend covered the curves: moved outside |
| 22 | reliability diagram of the posteriors | yes | legend hid a point: moved outside |
| 22 | share caught against padding words | yes | clean |
| 23 | entropy of a coin against p | yes | clean |
| 23 | Huffman tree for five symbols (TikZ) | yes | leaves D and E crowded in a draft: spread |
| 23 | mean code length against entropy, 300 distributions | yes | clean |
| 23 | cross-entropy against the model's probability | yes | clean |
| 24 | forward and reverse Gaussian fits to two peaks | yes | clean |
| 24 | mutual information by lag, with the shuffled baseline | yes | clean |
| 24 | counting bias against N, log-log | yes | clean |
| 24 | bits per character by context, with compressors | yes | clean |
| 25 | paths on contours, k = 1, 10, 100 | yes | shared y-range hid the k = 100 zig-zag: one range per panel |
| 25 | loss against step for three k, with predicted lines | yes | clean |
| 25 | people data, raw against standardised | yes | clean |
| 25 | Rosenbrock paths, fixed rate and backtracking | yes | caption claimed crowding at the start: rewritten to what the marks show |
| 26 | minibatch variance against B, with prediction | yes | prediction line hidden under the points: dashed and thick |
| 26 | excess loss against passes, four methods | yes | caption overstated the early gain: rewritten to the measured tenth of a pass |
| 26 | one run against its running average | yes | clean |
| 26 | tilted double well and 100 end points per noise level | yes | marks too small: larger, thicker crosses |
| 27 | five starts on a bumpy curve and a bowl | yes | clean |
| 27 | level curves, constraint line, gradient arrow | yes | clean (legend read at 300 dpi) |
| 27 | maximum-entropy distributions for three means | yes | clean |
| 27 | dual against primal, convex and non-convex | yes | clean |
| 28 | Filip's points, certified curve, normal-equations curve | yes | legend touched the curve near x = -6: moved to the empty lower right |
| 28 | digits against passes, SGD on standardised Longley | yes | clean |
| 28 | time against rows, four fitters, log-log (measured) | yes | caption first said all four grow linearly: QR and SVD do not here; rewritten |
| 28 | digits by fitter and problem (bars) | yes | clean |
| 10 | secants closing on the tangent (re-read) | yes | clean |
| 10 | the two differences at the kink of abs (re-read) | yes | clean (legend read at 300 dpi) |
