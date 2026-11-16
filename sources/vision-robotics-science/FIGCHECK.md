# Book 14 figure check

Every figure rendered on its own page at 130 dpi (`pdftoppm -r 130`, crops in the scratch directory under
`vision-robotics-science/figNN/`), read against its caption, its CSV or PNG and the prose that cites it. One row
per figure.

| figure | chapter | checked | defects found and fixed |
|---|---|---|---|
| fig:vrs:cameras-and-image-formation:pinhole | 1 | 2026-11-14 | the label "y (down)" sat on the Z dimension arrow, and "(X/Z, Y/Z)" on the dotted ray: the label moved left of the axis, the Z arrow shortened with a dotted leader, the point's label set left of the image plane. The ray's crossing is at Y/Z of the drawn point (0.54 at Z = 6.5 for Y = 1.6, with the plane at 2.2: 1.6 x 2.2 / 6.5 = 0.5415) |
| fig:vrs:cameras-and-image-formation:dolly | 1 | 2026-11-14 | the legend first sat on the near and far face curves, then (moved) hid the wall curve: set above the axes in one row. Near face flat at 28; wall crosses 64 between 4.50 and 4.75 (4.58 by formula); far face from 16.8 to 26.3; renders show the cube the same size and the wall growing, as the caption says |
| fig:vrs:cameras-and-image-formation:grid | 1 | 2026-11-14 | none. Outer lines bow outwards (barrel), the middle row and column are straight, the corner moves by 4.95 pixels ("about 5") |
| fig:vrs:cameras-and-image-formation:floor | 1 | 2026-11-14 | none. Left: false curves in the far floor; right: grey with a faint pattern, as the caption says |
| fig:vrs:cameras-and-image-formation:convergence | 1 | 2026-11-14 | the legend hid Gauss-Newton's step 4-5 segment, then (moved) the damped curve: set above the axes. Gauss-Newton 967 at step 1, peak 13,643 at step 3, ends at step 7; damped falls every step to 0.414 from step 9; 384 residuals, round, centred, sd 0.25-0.33 per axis (tested) |
| fig:vrs:object-detection:iou | 2 | 2026-11-15 | none. 6 x 4 boxes shifted by 3 and 1.5: intersection 3 x 2.5 = 7.5, union 40.5, IoU 0.185; the 60 x 40 version 0.84 (both tested) |
| fig:vrs:object-detection:anchors | 2 | 2026-11-15 | none. Four objects (square, the triangle sliver under it, large triangle, red square), four yellow anchors, one per object, sides 10/16/24 (tested from anchors.csv) |
| fig:vrs:object-detection:nms | 2 | 2026-11-15 | none. Boxes above 0.3 before / after NMS 6/3, 6/3, 8/4 (printed by the script); the green cross under the red circle has no box in either panel, as the caption says |
| fig:vrs:object-detection:curves | 2 | 2026-11-15 | the legend's entries contain commas, so pgfplots split them into five wrong entries ("one stage", "cross-entropy", ...): braced. Precision at recall 0.7: 0.79 / 0.89 / 0.81; focal ends at recall 0.8745 ("0.87"); the set curve is below both one-stage curves at every shared step (tested) |
| fig:vrs:segmentation:unet | 3 | 2026-11-15 | "stride 2" and "up x2" labels sat on the size labels (64^2 x 8, 32^2 x 16): set sloped along the arrows. Sizes 64/32/16 with 8/16/32 channels match segnets.UNet (width 8) |
| fig:vrs:segmentation:masks | 3 | 2026-11-15 | none. Two held-out scenes: small cross (FCN a sliver, U-Net a blob without the arms' corners) and a circle (FCN takes part of its lower edge as square, U-Net exact), as the caption says |
| fig:vrs:segmentation:prompt | 3 | 2026-11-15 | the first version used the segmentation validation set, not the prompted model's, so the wrong scene appeared: fig_masks.py now imports prompted.data. Mask 0 the circle alone, 1 and 2 the pair; predicted IoU 0.28/0.74/0.80 (tested from prompt.csv) |
| fig:vrs:tracking-and-video-understanding:loop | 4 | 2026-11-15 | none; the "boxes" label is close to the arrow head but legible |
| fig:vrs:tracking-and-video-understanding:paths | 4 | 2026-11-15 | none. Tracks swap between balls 1 and 2 at the circled meeting near frame 22; switches 8/10/2 and 381/6/8 (tested from mota.csv) |
| fig:vrs:tracking-and-video-understanding:actions | 4 | 2026-11-15 | the four tick labels ran into one another: two lines each. Frame model 0.920/0.492/0.096/0.492, motion models 1.000 on the three backgrounds, shuffled means 0.23 and 0.51 (tested from actions.csv) |
| fig:vrs:multi-view-geometry:epipolar | 7 | 2026-11-15 | first drawn as a flat diagram that did not show the ray's images on the second plane; redrawn in oblique 3D: the three ray points project onto the second plane's row through x_2 (computed: u = 2.733, 3.4, 3.733 at z = 1); "baseline" and "other points" labels moved off the lines |
| fig:vrs:multi-view-geometry:epilines | 7 | 2026-11-15 | none. Nine matches each on its line; lines nearly horizontal and diverging to the right, so converging left, towards the epipole at u = -5,680 (exercise 1) |
| fig:vrs:multi-view-geometry:ransac | 7 | 2026-11-15 | none. Formula 26 at 20 %, about 7,000 at 60 %, simulated dots on the line; drift 37-162 mm chained against 5-23 mm after bundle adjustment (drift.csv parsed from outputs s10 and s11) |
| fig:vrs:explaining-vision-models:maps | 5 | 2026-11-15 | none. Top row trained, bottom row fully re-initialised; gradient and SmoothGrad turn to noise, gradient times input and integrated gradients still draw the boot; occlusion blocky as its 4-pixel patches |
| fig:vrs:explaining-vision-models:curves | 5 | 2026-11-15 | both legends first sat on the curves: moved above the axes, two columns. Cascade 0.870 for integrated gradients at 3 layers, gradient 0.046, occlusion 0.683 (cascade.csv); deletion curves start at 0.87, random order highest (deletion.csv) |
| fig:vrs:depth-and-point-clouds:stereo | 8 | 2026-11-15 | the u_L - c and u_R - c labels sat on the image planes and the red ray: geometry enlarged (f = 1.5) and labels moved outside the optical axes. Image points computed: u_L - c = 1.5 x 1.2 / 4.2 = 0.43, u_R - c = -0.64, both on their rays |
| fig:vrs:depth-and-point-clouds:error | 8 | 2026-11-15 | none. Five bands, measured 0.024-0.271 m against the rule 0.024-0.275 m (stereo.csv parsed from output s02), Z^2 growth visible |
| fig:vrs:depth-and-point-clouds:depth | 8 | 2026-11-15 | none. Room 0 at scale 2: truth 3.45-18.15 m; L1 panel visibly darker (1.71-9.21 m, half the truth); rescaled SI panel matches the truth's grey levels |
| fig:vrs:depth-and-point-clouds:pooling | 8 | 2026-11-15 | none. Legend in the empty lower right; max 1.000 to 64 points, 0.986 at 32; the three between 0.718 and 0.746 at 8 (pooling.csv, tested) |
| fig:vrs:project-a-small-detector:pipeline | 6 | 2026-11-15 | the "worst slice" arrow label ran into the fixes box: label dropped, the box now says "fixes for the worst slice" |
| fig:vrs:project-a-small-detector:iou | 6 | 2026-11-15 | none. Curves touch at 0.5 (0.800/0.795), part around 0.7-0.8 (0.467/0.432 at 0.75), both near 0 above 0.85 (iou.csv, tested) |
| fig:vrs:project-a-small-detector:slices | 6 | 2026-11-15 | none. Ten groups in step order, legend above; finer grid longest in every group, oversampled grey shorter than first (slices.csv parsed from s07/s08, tested) |
| fig:vrs:project-a-small-detector:worst | 6 | 2026-11-15 | none. Grey objects on texture hard to see by eye too, which is the point; box counts 7 and 10 match the script's printout (scenes 13, 18, 30, 52) |
| fig:vrs:neural-radiance-fields:ray | 9 | 2026-11-15 | caption said "0.6 m the ray spends in the blue sphere"; the samples span 0.61 m between centres but the chord is longer: caption now says "the seven samples that fall inside". Weights 0.983 and 0.017 match ray.csv (tested) |
| fig:vrs:neural-radiance-fields:renders | 9 | 2026-11-15 | none. Five tiles in caption order; L = 0 smudged with a flat floor, L = 2 and 6 draw the squares, L = 10 smears the near floor (looked at the PNG) |
| fig:vrs:neural-radiance-fields:curves | 9 | 2026-11-15 | legend sat on the raw curve: moved to the empty upper left. End values 18.19 and 24.92 (curves.csv, tested) |
| fig:vrs:neural-radiance-fields:spectral | 9 | 2026-11-15 | none. Legend above the axes; the step-5000 curve shows the fast ripples at about two thirds height, matching s08's 36 % missing |
| fig:vrs:gaussian-splatting:projection | 10 | 2026-11-15 | the label of the projected covariance sat on "image plane": moved right, arrow now leaves the label's top edge |
| fig:vrs:gaussian-splatting:renders | 10 | 2026-11-15 | none. Six tiles, two rows in caption order; NeRF haze from above and the splats' blurred floor visible as described (looked at the PNG) |
| fig:vrs:gaussian-splatting:curves | 10 | 2026-11-15 | none. Dip at step 500 and crossing at 1,250 as captioned; count 500 to 976 by 1,500 on the right axis (curves.csv, tested) |
| fig:vrs:gaussian-splatting:ratios | 10 | 2026-11-15 | x tick labels 16-32 ... 128+ ran together: chart widened to 11 cm. Counts sum to 971; 153+139+158+71 = 521 above 16 (ratios.csv, tested) |
| fig:vrs:project-a-nerf-of-a-small-scene:cameras | 11 | 2026-11-15 | side view: the legend hid the acceptance camera and its sight line; now two columns above the data, ymax 3.5. Angles 3.6 and 42.6 degrees match s02 (tested) |
| fig:vrs:project-a-nerf-of-a-small-scene:renders | 11 | 2026-11-15 | none. Five tiles in caption order; the first run's table top shows the floor through it, the one-degree run is blurred everywhere (looked at the PNG) |
| fig:vrs:project-a-nerf-of-a-small-scene:curves | 11 | 2026-11-15 | the legend covered the four lower curves: moved outside on the right. Bar crossed at 3.1 min, end 28.0 after 7.0 (curves.csv, tested) |
| fig:vrs:project-a-nerf-of-a-small-scene:surfaces | 11 | 2026-11-15 | the bar labels had two decimals and ran into each other, the tick labels "table top" and "legs and edge" overlapped, and the sky's passing bar (36.2) was clipped: one decimal, chart widened to 11.5 cm, ymax 40, legend above |
| fig:vrs:robot-kinematics-and-dynamics:arm | 12 | 2026-11-15 | the $q_2$ label sat on "$l_2 = 0.8$ m" and $x_0$ on the $q_1$ arc: $l_2$ label moved left of the link, $x_0$ shortened with its label below |
| fig:vrs:robot-kinematics-and-dynamics:path | 12 | 2026-11-15 | the arms were drawn at wrong elbow positions and the function was misnamed elbow-down: now elbow up from path_arms.csv (coordinates tested against the CSV); the bulge of 0.29 m visible |
| fig:vrs:robot-kinematics-and-dynamics:workspace | 12 | 2026-11-15 | caption said the maximum ring was at 1.2 m: it is 0.71 at 0.8 m (tested); the dashed edge circles were hidden under the outer dots and were removed, caption names the radii |
| fig:vrs:robot-kinematics-and-dynamics:energy | 12 | 2026-11-15 | none. Explicit 10 ms reaches 2.56 J, 1 ms 0.12 J; semi-implicit flat at this scale (energy.csv, tested) |
| fig:vrs:classical-control:loop | 13 | 2026-11-15 | "error e" label crowded between the sum and the controller box: boxes spread out, nothing overlaps now |
| fig:vrs:classical-control:steps | 13 | 2026-11-15 | none. P oscillates 0 to 2 m, PD kd 8 settles without overshoot; PD on the slope 53 mm short, windup sails to 2 m, clamped barely overshoots (steps.csv, tested) |
| fig:vrs:classical-control:versus | 13 | 2026-11-15 | legend inside the plot overlapped the diagonal and a point: moved outside right; all 92 points above the line (versus.csv, tested) |
| fig:vrs:classical-control:region | 13 | 2026-11-15 | none. Blue (10 N) inside grey (no limit); positive pole speeds lost first (region.csv, tested) |
| fig:vrs:model-predictive-control:receding | 14 | 2026-11-15 | none. Plan at t (blue dashed) and at t+1 (grey dotted) under the constraint line; horizons offset by one step; labels clear |
| fig:vrs:model-predictive-control:cart | 14 | 2026-11-15 | y range cut LQR at -1.45: extended to -1.5. Hard MPC flat on -1.000, soft passes by 9.1 cm, LQR 45 cm past (cart.csv, tested) |
| fig:vrs:model-predictive-control:swingup | 14 | 2026-11-15 | the method filter in the addplot options drew all four methods in each plot: moved into the table options with x expr; now shooting 542.0, CEM 563.8, iLQR 469.6, collocation 295.3 (swingup.csv, tested) |
| fig:vrs:model-predictive-control:iterations | 14 | 2026-11-15 | none. Warm at 100 for two steps then 1-2; cold 13 steps at the cap; dashed budget at 3 (iterations.csv, tested) |
| fig:vrs:state-estimation:cycle | 15 | 2026-11-15 | none. Four analytic Gaussians; updated curve narrower than both sources, mean 1.37 between 1 and 1.6 (values tested) |
| fig:vrs:state-estimation:drive | 15 | 2026-11-15 | caption first said the band shrinks: it widens from 0.20 to 0.24 m; corrected and tested (drive.csv) |
| fig:vrs:state-estimation:coverage | 15 | 2026-11-15 | caption said "peaks" at 96.8 %: 31.6 x covers 98.9 %; reworded to "closest to 95 %"; NIS 0.975 not 0.98 (coverage.csv, tested) |
| fig:vrs:state-estimation:particles | 15 | 2026-11-15 | none. Two mirror peaks at 0.1 s and 5 s, one at 6.5 m at 6 s, one at 2 m at 15 s (particles.csv, tested) |
| fig:vrs:simulators:cone | 16 | 2026-11-15 | first draw: force label on the ball, depth marker too small to read, cone hid the block: depth drawn at 0.3, arrow below the floor, cone translucent over the block, angle label outside the cone |
| fig:vrs:simulators:slide | 16 | 2026-11-15 | none. Both curves on Coulomb's 16.99 below 10 ms; smoothed 16.13 at 25 ms and 24.92 at 50, impulses 14.55 at 50 (slide.csv, tested) |
| fig:vrs:simulators:scene | 16 | 2026-11-15 | first render (extent 2 m) made the block 3 px wide: zoomed to extent 1.3 m; hand touches the block in the middle frame; block 5.8 cm right at the end |
| fig:vrs:simulators:energy | 16 | 2026-11-15 | first version mixed spring energy in contact (spurious 1.32 at 15 ms): in-flight energy only; height 5 to 6 cm; 1 ms at rest after 3.0 s, 15 ms after 2.3 s, 19 ms peaks 25.6 (energy.csv, tested) |
| fig:vrs:visuomotor-and-diffusion-policies:pipeline | 17 | 2026-11-15 | first draw: boxes crowded and the keypoints label across the features box: wider spacing, state arrow into the features box from below, label under its arrow |
| fig:vrs:visuomotor-and-diffusion-policies:first | 17 | 2026-11-15 | none. Demonstrations 44 % up, none level; regressor all within 0.07 m/s of level; mixture 43 % up, denoiser 52 % up with 1 % level (first_actions.csv, tested) |
| fig:vrs:visuomotor-and-diffusion-policies:success | 17 | 2026-11-15 | first draw: legend over the regression points, a hit at 1.00 on the frame, "diffusion, chunks" broke the CSV parser: legend below, ymax 1.05, renamed "chunked diffusion" (success.csv, tested) |
| fig:vrs:visuomotor-and-diffusion-policies:steps | 17 | 2026-11-15 | none. Clipped 74/78/76/62/24/0/2 % at 50 to 1 steps; plain 28 % at 50, 42 % at 20, at most 2 % below (steps.csv, tested; timed column dropped so the CSV reproduces) |
| fig:vrs:sim-to-real:pair | 18 | 2026-11-15 | none. Three boxes and the policy; train/test arrow from sim, dashed test-only arrow from real; labels clear of the lines |
| fig:vrs:sim-to-real:factors | 18 | 2026-11-15 | first draw: value labels at 1.00 ran into the frame: ymax 1.15, ticks 0/0.5/1. Bars 0.45/0.99/0.50/1.00/1.00/0.08 (factors.csv, tested) |
| fig:vrs:sim-to-real:methods | 18 | 2026-11-15 | none. Five dots per column; sim-only 1.00 in sim and 0.08-0.13 on the robot; randomised 0.59-1.00 and 0.12-0.95 (methods.csv, tested) |
| fig:vrs:sim-to-real:width | 18 | 2026-11-15 | none. Means peak at 0.75 (0.92) on the robot; sim mean 1.00 to width 0.5, 0.64 at 2.5; legend below the axis label (width.csv, width_mean.csv, tested) |
| fig:vrs:vision-language-action-models:sequence | 19 | 2026-11-15 | first draw had two queries and 24 tokens from an older model: redrawn with three queries ($q_x$, $q_y$, $q_h$), 25 tokens, three output tokens; braces clear of the labels |
| fig:vrs:vision-language-action-models:pairs | 19 | 2026-11-15 | none. 4 x 4 cells with values, held-out diagonal outlined; seen 0.30-0.80, held out 0.45-0.80, seen mean 0.625 (pairs.csv, tested) |
| fig:vrs:vision-language-action-models:bins | 19 | 2026-11-15 | none. Replayed 0.29/1.00/1.00, model 0.69/0.62/0.37 at 8/64/256 bins; legend above the frame (bins.csv, tested) |
| fig:vrs:vision-language-action-models:arms | 19 | 2026-11-15 | first draw: value labels of neighbouring bars ran into each other; labels rotated, bars widened. Own 0.62/0.64 and 0.47/0.61, shared 0.55/0.62 and 0.47/0.51 (arms.csv, tested) |
| fig:vrs:world-models:frames | 20 | 2026-11-15 | first draw: a pgfplots matrix plot of 12 x 1,024 cells exceeded TeX's memory: now a PNG sheet with light frames and TikZ labels. True rod, pixel rod sharp and off by 10 steps, latent rod blurred into an arc at 20 (frames.png) |
| fig:vrs:world-models:horizon | 20 | 2026-11-15 | first draw: y ticks 0-6 with a hidden x10^-2: fixed ticks. Pixels 0.0028 to 0.0640, best at 1 step and worst from 5; latents 0.0087/0.0069 to 0.0525/0.0481 (horizon.csv, tested) |
| fig:vrs:world-models:loop | 20 | 2026-11-15 | first draw: "first torque" over the cross-entropy box and "5 times" on its arrow: boxes spread, label on two lines, arrow bent left with its label beside it |
| fig:vrs:world-models:exploit | 20 | 2026-11-15 | none. 200 points from -121 to -1, along the dashed diagonal; mean promised -72.8, real -74.3, correlation 0.97 (exploit.csv, tested) |
| fig:vrs:graph-neural-networks:round | 22 | 2026-11-15 | none. Three neighbours into i, d two bonds away greyed, the update formula beside |
| fig:vrs:graph-neural-networks:wl | 22 | 2026-11-15 | none. A hexagon of six C and two triangles of three, labels below |
| fig:vrs:graph-neural-networks:smoothing | 22 | 2026-11-15 | none. Log outside part 1 to 2.3e-4 with the lambda_2 line through k = 16; nearest class mean 0.48, peak 0.99, 0.367 at 64 above the dotted 1/3 (smoothing.csv, tested) |
| fig:vrs:graph-neural-networks:squashing | 22 | 2026-11-15 | none. Bars 1.00/0.326/0.125 against chance 0.25/0.125/0.0625 (squashing.csv, tested) |
| fig:vrs:geometric-and-equivariant-networks:square | 23 | 2026-11-15 | none. Commuting square: molecule, turned, forces, R F; arrow labels clear of the boxes |
| fig:vrs:geometric-and-equivariant-networks:gap | 23 | 2026-11-15 | none. Plain 3.16/0.925/0.456 falling, augmented 0.31/0.204/0.158 below it, log x (gap.csv, tested) |
| fig:vrs:geometric-and-equivariant-networks:curves | 23 | 2026-11-15 | none. Log-log; distances 0.233/0.040/0.038 lowest, MLP 1.23/0.69/0.59, EGNN 1.30/0.255/0.331 rising at 10^4 as the text says (curves.csv, tested) |
| fig:vrs:geometric-and-equivariant-networks:flip | 23 | 2026-11-15 | none. Eight filled points and eight circles, no circle on its point: the frames differ; equal axes (flip_a/b.csv, tested) |
| fig:vrs:protein-structure:levels | 24 | 2026-11-16 | fixed: the tertiary and quaternary labels touched their drawings; moved down. Eight lettered residues, a helix, one folded chain, two chains |
| fig:vrs:protein-structure:maps | 24 | 2026-11-16 | none. Four 64 x 64 maps: true contacts, MI, APC, model; the light band of near pairs; MI's mistakes in rows and columns as the caption says (maps.png) |
| fig:vrs:protein-structure:depth | 24 | 2026-11-16 | none. Log x 30-1000; APC 0.093/0.212/0.442/0.847 below the model 0.185/0.298/0.518/0.867; dashed 0.5 (depth.csv, tested) |
| fig:vrs:protein-structure:reliability | 24 | 2026-11-16 | none. Two flat lines near 44 (1,000) and 38 (30) against the dashed diagonal: the head is uninformative, as the text says (reliability.csv, tested) |
| fig:vrs:molecules-and-materials:three-ways | 25 | 2026-11-16 | fixed: atom 2's letter was smaller than the others and the labels 0 and 2 sat on bonds; moved. Bonds checked against s01's list; strings as printed |
| fig:vrs:molecules-and-materials:splits | 25 | 2026-11-16 | fixed: legend entries crowded; column sep added. Network 0.098/0.146 with sd bars below trees 0.162/0.208 (splits.csv, tested) |
| fig:vrs:molecules-and-materials:generators | 25 | 2026-11-16 | fixed: legend entries crowded. Strings 0.92/0.95/0.88, grower 1.00/0.92/0.90 (generators.csv, tested) |
| fig:vrs:molecules-and-materials:screen | 25 | 2026-11-16 | fixed: legend entries crowded. Grey cloud along the diagonal, 74 screen points near it, 50 search points at predicted 1.1, 8 at exact 0 (caption says so) |
| fig:vrs:project-a-simulated-arm:scene | 21 | 2026-11-16 | none. Two-link arm from the origin, hand (red) above the table, block (orange) at 1.03 m, mark (green) 25 cm to its left, as the caption says |
| fig:vrs:project-a-simulated-arm:success | 21 | 2026-11-16 | fixed: legend entries crowded. Controller 1.00 everywhere; policy 0.45/0.43/0.45/0.41/0.43 with Wilson bars (success.csv, tested) |
| fig:vrs:project-a-simulated-arm:starts | 21 | 2026-11-16 | none. 100 starts above and below the dashed diagonal, crosses and circles spread over both, as the caption says (starts_*.csv, tested) |
| fig:vrs:project-a-simulated-arm:pipelines | 21 | 2026-11-16 | none. Two rows of four boxes into the cell; the dashed label clear of the boxes |
| fig:vrs:weather-and-neural-simulators:rmse | 26 | 2026-11-16 | none. Persistence peaks near 5.5 by day 4, climatology flat at 3.6, numerical crosses it near day 6, learned steppers near 9-10; dotted line at 5.15 as the caption says (rmse.csv, tested) |
| fig:vrs:weather-and-neural-simulators:front | 26 | 2026-11-16 | none. Truth drops steeply near x = 0.56; the operator's curve is shallower with overshoot on both sides; the 64 markers lie on it (front_*.csv, tested) |
| fig:vrs:weather-and-neural-simulators:ensemble | 26 | 2026-11-16 | none. Member above mean, spread well under both, rising to about 1.9 at day 10 (ensemble.csv, tested) |
| fig:vrs:health-and-medical-data:auc | 27 | 2026-11-16 | none. Four bars falling from 0.92 to 0.84 with interval whiskers, labels under each (auc.csv, tested) |
| fig:vrs:health-and-medical-data:process | 27 | 2026-11-16 | none. Patient to illness and symptoms, symptoms to testing, illness and testing to the record, as the caption says |
| fig:vrs:health-and-medical-data:reliability | 27 | 2026-11-16 | none. A+B near the diagonal, a little high at the top; site C's riskier tenths below it (reliability_*.csv, tested) |
| fig:vrs:health-and-medical-data:decision | 27 | 2026-11-16 | none. Model curve above treat-all and zero everywhere; treat-all crosses zero near 3 % (decision.csv, tested) |
| fig:vrs:models-as-scientific-tools:loop | 28 | 2026-11-16 | none. Results to surrogate to acquisition to laboratory and back, labels clear of the arrows after widening the spacing |
| fig:vrs:models-as-scientific-tools:hours | 28 | 2026-11-16 | none. Log axis; random median near 76 with a tall box, the two loops' boxes below its lower quartile; tick labels wrapped after a first render overlapped (hours.csv, tested) |
| fig:vrs:models-as-scientific-tools:best | 28 | 2026-11-16 | caption corrected after render: the forest reaches the top at 51 h and the GP at 81 h, not 60 and 120 (best.csv, tested) |
| fig:vrs:models-as-scientific-tools:rediscovery | 28 | 2026-11-16 | none. Lookup 99.3 on training sentences, zeros elsewhere, values printed on bars (rediscovery.csv, tested) |
| fig:vrs:time-dependent-science-data:periodogram | 29 | 2026-11-16 | window peaks at 1 and 2 per day; data peaks at 0.27, 0.73, 1.27 and 1.73 per day; labels clear; caption updated for the 1.73 alias |
| fig:vrs:time-dependent-science-data:folded | 29 | 2026-11-16 | both folds give one clean cycle; alias fold slightly more scattered, as captioned |
| fig:vrs:time-dependent-science-data:ode | 29 | 2026-11-16 | 30 observations to 15; ODE keeps phase, under-damped; GRU near zero by about 27; legend clear of curves |
| fig:vrs:time-dependent-science-data:mass | 29 | 2026-11-16 | field drops from 3.2 to 2.50 within about 5 time units; flux and truth overlap at 3.2; legend moved off both lines |
| fig:vrs:project-a-graph-network-for-molecules:flow | 30 | 2026-11-16 | five boxes, arrows clear; right column widened so no word is hyphenated; caption matches the flow |
| fig:vrs:project-a-graph-network-for-molecules:ablation | 30 | 2026-11-16 | eight bars with seed ranges, dashed default line at 0.3329; tick labels rotated and readable; trees off-chart stated in caption |
| fig:vrs:project-a-graph-network-for-molecules:mae | 30 | 2026-11-16 | three bars per split with seed ranges; legend clear of bars; scaffold bars higher than random as stated |
| fig:vrs:project-a-graph-network-for-molecules:rings | 30 | 2026-11-16 | five ring slices, three models; legend moved above the axis after it covered the 4- and 5-ring bars; counts in caption match rings.csv |
