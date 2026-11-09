# Figure check, Book 4

Every figure read on its own page at 130 dpi. A defect found is logged with its fix.

| Chapter | Figure | Page read | Result |
|---|---|---|---|
| 01 | fig:rl:bandits:posteriors | 18 PDF | Clean |
| 01 | fig:rl:bandits:testbed | 19 PDF | Legend sat on the greedy curve; moved below the panels; clean |
| 01 | fig:rl:bandits:hardeasy | 20 PDF | Legend hid part of the greedy line; moved below the panels; clean |
| 01 | fig:rl:bandits:regret | 21 PDF | Clean: legend clear, bands narrow |
| 02 | fig:rl:markov-decision-processes:loop | 30 PDF | Clean |
| 02 | fig:rl:markov-decision-processes:hist | 34 PDF | Clean |
| 02 | fig:rl:markov-decision-processes:diagram | 35 PDF | Clean; arrows checked against P, each state sums to 1 |
| 02 | fig:rl:markov-decision-processes:arrows | 40 PDF | Clean; six near-prize squares counted |
| 02 | fig:rl:markov-decision-processes:gamma | 41 PDF | Legend hid the near curve from 0.8 to 0.89; moved to the lower right; re-read |
| 03 | fig:rl:dynamic-programming:heat | 52 PDF | Clean; the hook's "near half" was wrong against sweep 5, so the prose was changed |
| 03 | fig:rl:dynamic-programming:stable | 53 PDF | Clean; legend clear of both curves |
| 03 | fig:rl:dynamic-programming:error | 57 PDF | Caption said "whatever its discount" for one curve; changed |
| 03 | fig:rl:dynamic-programming:sweeps | 57 PDF | Clean |
| 04 | fig:rl:monte-carlo-and-temporal-differences:curves | 68 PDF | Clean; caption of the output above it reworded |
| 04 | fig:rl:monte-carlo-and-temporal-differences:targets | 72 PDF | Clean; the flat table has no bar, and the caption names it |
| 04 | fig:rl:monte-carlo-and-temporal-differences:backup | 73 PDF | Clean |
| 04 | fig:rl:monte-carlo-and-temporal-differences:family | 75 PDF | Clean |
| 05 | fig:rl:q-learning-and-sarsa:map | 85 PDF | Clean; paths match the seed 0 output, 19 and 13 moves |
| 05 | fig:rl:q-learning-and-sarsa:online | 86 PDF | Clean; axis cut at -110, stated in the caption |
| 05 | fig:rl:q-learning-and-sarsa:epsilon | 87 PDF | First draft showed only powers of ten on x; ticks written out; -60 explained in the caption |
| 05 | fig:rl:q-learning-and-sarsa:errors | 93 PDF | First draft had one y label; ticks written out; order matches the output |
| 06 | fig:rl:project-a-gridworld-lab:lab | 99 PDF | Clean |
| 06 | fig:rl:project-a-gridworld-lab:gaps | 106 PDF | Clean; two panels, legend below |
| 06 | fig:rl:project-a-gridworld-lab:bugs | 109 PDF | Arrows first started at cell centres; centred. Each panel matches the printed greedy path |
| 06 | fig:rl:project-a-gridworld-lab:shaped | 112 PDF | Loop box checked against the printed path, squares 14 and 19; left and right panels agree |
| 07 | fig:rl:deep-q-learning:loop | 127 PDF | First draft had two labels over boxes; boxes rearranged |
| 07 | fig:rl:deep-q-learning:ablation | 128 PDF | Titles first collided with tick labels; spacing raised. Medians match s08's printed rows |
| 07 | fig:rl:deep-q-learning:qhonest | 129 PDF | Legend first covered the red curve; y range raised. Points match s09 |
| 07 | fig:rl:deep-q-learning:fall | 131 PDF | Extra ticks first collided (2.4 over 2); limits drawn as lines. Caption rewritten from the trace: the pole leans, it isn't held upright |
| 08 | fig:rl:improving-dqn:bias | 135 PDF | Points match s01; the 1/sqrt(pi) mark sits on the m = 2 point |
| 08 | fig:rl:improving-dqn:blind | 144 PDF | Legend first covered the uniform point at n = 8; y range raised to 10^6. Points match s08's medians |
| 08 | fig:rl:improving-dqn:projection | 147 PDF | Arrow labels first ran into the top frame and the legend; legend moved outside, y range raised. Bars match the caption's split |
| 08 | fig:rl:improving-dqn:ablation | 152 PDF | Intervals match the cached CSVs; caption's "and so is the removal" was ambiguous, rewritten |
| 09 | fig:rl:policy-gradients:estimate | 158 PDF | Legend first covered the line twice; y range widened and legend moved to the empty corner. Points match s02 |
| 09 | fig:rl:policy-gradients:variance | 164 PDF | Bars and ranges match s07's five seeds |
| 09 | fig:rl:policy-gradients:cartpole | 166 PDF | Legend first covered the whole-return curve; moved outside. Final medians match the cached run (332, 452, 497) |
| 09 | fig:rl:policy-gradients:entropy | 168 PDF | Caption first said the curves part at 200 pulls; the CSV shows 300. Endpoints match s11 (54%, 64%) |
| 10 | fig:rl:actor-critic-and-gae:loop | 181 PDF | TikZ; labels clear of the boxes; arrows match the listing's order (act, step, value, advantages) |
| 10 | fig:rl:actor-critic-and-gae:weights | 183 PDF | Caption first said the 1/e steps were "close to" the rule; at lambda 0.5 they are not (1.4 against 2.0), rewritten with both sets. Curves match weights.csv |
| 10 | fig:rl:actor-critic-and-gae:biasvar | 185 PDF | y tick label printed as 5 x 10^-2; fixed ticks. Points match s03's output |
| 10 | fig:rl:actor-critic-and-gae:lambda | 187 PDF | x tick labels 0.9, 0.95 and 1 ran together; lambda now evenly spaced as categories, marks only. Intervals match lambda.csv |
| 11 | fig:rl:trpo-and-ppo:bigstep | 194 PDF | Points match s01's output; legend outside the axes |
| 11 | fig:rl:trpo-and-ppo:natural | 198 PDF | The two natural paths overlap as the caption says; plain paths differ. Steps match s04 (14, 22 marks) |
| 11 | fig:rl:trpo-and-ppo:clip | 202 PDF | Kinks at 0.8 and 1.2 on the right sides; dashed surrogate visible where the clip binds |
| 11 | fig:rl:trpo-and-ppo:runs | 205 PDF | Legend first split "plain, 10 epochs" into two entries and mislabelled every curve; braced. Right panel first zigzagged between 9 and 500 (median over whichever seeds ended an episode); now each seed's value is held. Right y label clipped into the left panel; shortened, gap widened. Caption time updated after the rerun (4.6--7.2 s) |
| 12 | fig:rl:continuous-control:bodies | 211 PDF | Caption first ran beside the picture (no paragraph break after the tikzpicture); \par added to every figure of the chapter. q2 arc and label added. "Drawn to scale" removed: the pendulum's rod is drawn longer than the reacher's links |
| 12 | fig:rl:continuous-control:bias | 219 PDF | x ticks every 2,000 overlapped; ticks every 4,000. TD3 ran off the top before 8,000 steps; axis starts at 8,000 and the caption says what lies before. y label "Q -- true" spaced badly; reworded |
| 12 | fig:rl:continuous-control:ablation | 219 PDF | A table in an omfigure (no table environment in the series); fits the text width; header reworded as for the bias figure |
| 12 | fig:rl:continuous-control:squash | 222 PDF | Histogram drawn shifted half a bin right (bin centres given to an interval bar chart, which reads left edges): the bars sat below the curve near +1. CSV now holds left edges plus the closing edge. Crowded x ticks thinned; legend shows an area for the histogram |
| 12 | fig:rl:continuous-control:alpha | 225 PDF | Log ticks printed as 10^-0.5; explicit ticks 0.03, 0.1, 0.3. Right y label collided with the left panel's last tick; panels moved apart. Legend sat 1.2 cm below the axes; brought up |
| 12 | fig:rl:continuous-control:returns | 226 PDF | Reacher x ticks crowded; smaller font. Legend gap as above. PPO curve on the log axis is a different measurement (training episodes), and the caption says so |
| 14 | fig:rl:imitation-learning:paths | 242--243 PDF | Coverage panel drawn as an interval bar chart on a log axis: bars hung from the top and every bin edge was a tick label, all overlapping. Now step lines, ticks per decade. Legend entries with commas split into four; braced. Legend covered the histogram's peak, then the axis label; moved below, clear of both. Caption said five bins a decade: there are six |
| 14 | fig:rl:imitation-learning:horizon | 246 PDF | Left legend covered the cloning curve; y range raised to 0.9 so the curve runs under it. Right legend covered the cloning points; moved below the axes. Colours checked at 260 dpi |
| 14 | fig:rl:imitation-learning:labels | 248 PDF | Legend covered the worst-seed bar of the 42,000-label point; legend moved to the top centre, y range raised. DAgger's first point is the cloning point it starts from, said by the legend (0 to 3 iterations) |
| 14 | fig:rl:imitation-learning:paths | 252 PDF (re-check) | Right legend now below the axes, clear of the histogram and of the axis label; left legend sits over empty road above the curves |
| 15 | fig:rl:inverse-rl-and-reward-learning:arrow | 264 PDF | TikZ; labels clear of the arrows |
| 15 | fig:rl:inverse-rl-and-reward-learning:transfer | 271 PDF | The clone's dashed paths ran under the planner's and two of its four walks could not be seen; now offset by 0.2 cell and thicker, with a cross where a walk sticks; caption says both. Corners checked against the CSV: top left and middle reach the goal, top right sticks at (7, 3), bottom left at (1, 0) |
| 15 | fig:rl:inverse-rl-and-reward-learning:loop | 276 PDF | Four series shifted sideways so their bars do not hide each other; legend above the axes; the fooled series far below the rest, as the text says |
| 13 | fig:rl:project-ppo-from-scratch:acceptance | 239 PDF | Ten seeds, dashed bar at 475; the dips to 160--260 before 102,400 steps and nothing below 492 after 128,000 match the caption and the CSV |
| 13 | fig:rl:project-ppo-from-scratch:dashboard | 241 PDF | The legend sat on the "steps (thousands)" labels; moved down. KL on a log axis, explained variance under 0 at the end, entropy flat near 0.49 for the time-limit mutant, as the caption says |
| 13 | fig:rl:project-ppo-from-scratch:ablation | 242 PDF | Two panels of labelled rows; CartPole intervals and pendulum worst-to-best bars read against ablation.csv and pendulum.csv; the four broken pendulum removals sit near -1,000 and beyond, clipping and advantage normalisation with long bars |
| 16 | fig:rl:monte-carlo-tree-search:phases | 290 PDF | TikZ. Panel titles sat at different heights (descenders); now on one baseline. The new leaf was white in the backup panel and shaded in the others; now shaded throughout |
| 16 | fig:rl:monte-carlo-tree-search:visits | 292 PDF | Stacked bars with counts printed, 290 and 277 for the drawing corners, read against visits.csv |
| 16 | fig:rl:monte-carlo-tree-search:error | 295 PDF | Legend touched the left x label; moved down. The caption's "10 to 20 points" was not what the data show (up to 27.5 from 10 to 30, at most 15 after); rewritten and tested. The dotted 17% line now named in the caption |
| 17 | fig:rl:alphazero:puct | 304 PDF | TikZ with the numbers of exercise 1. The three U formulas ran into each other; split over two lines and spread apart. Scores read against puct_hand.py |
| 17 | fig:rl:alphazero:loop | 309 PDF | TikZ. Arrow labels sat on the box edges and on the training box's formula; boxes moved apart |
| 17 | fig:rl:alphazero:seeds | 311 PDF | Bands from the best seed to the worst, medians as lines, read against loop.csv; the legend covered the raw band's top at iterations 1--3, moved below the axes. Right panel: medians and ranges read against players.csv |
| 17 | dat:rl:alphazero:frontier | 313 PDF | The table overflowed by 20 pt with a network column; the column became a note under the table. Every figure checked against ledger F1 and F2 |
| 18 | fig:rl:model-based-rl:flows | 311 PDF | TikZ. The arrow label "imagined steps" sat on the planner box; boxes spread apart and the label put above the arrow |
| 18 | fig:rl:model-based-rl:rollout | 315 PDF | Log y, medians dashed and 90th percentiles thin, read against rollout.csv (k = 30: 1.03 and 8.54; k = 100: 4.08 and 76.2). The caption's "near 1 degree" became "under about 1 degree" (0.06 to 1.03 up to k = 30) |
| 18 | fig:rl:model-based-rl:loop | 319 PDF | First version had y down to -1800 and the model-based points were a blur at the top; y now -700 to 0 with SAC's -1630 at 2,000 steps named in a note. The note first sat on SAC's line; moved right. Points read against loop_mb.csv and loop_sac.csv |
| 18 | fig:rl:model-based-rl:imagined | 322 PDF | x tick labels ran into each other (-140-120-100); ticks every 40. Shares and largest gaps (29%, 82; 0%, 19) recomputed from the CSVs in test_prose_numbers |
| 18 | dat:rl:model-based-rl:muzero | 325 PDF | Text box; every figure checked against ledger F3 (Table 1 of the v2 preprint) |
| 19 | fig:rl:project-alphazero-on-a-small-board-game:board | 346 PDF | TikZ board; stones placed from play(2).play(2).play(1) with row 0 at the top of `ConnectK`; visits and values read against s04's output. The arrow marks column 3 |
| 19 | fig:rl:project-alphazero-on-a-small-board-game:loop | 347 PDF | TikZ. The "positions" label touched the window box; boxes moved 0.3 cm apart |
| 19 | fig:rl:project-alphazero-on-a-small-board-game:seeds | 350 PDF | Medians and bands read against accuracy.csv (first iteration 0.475 / 0.34, last 0.755 / 0.55); losses against record.csv, seed 0 = s06's output |
| 19 | fig:rl:project-alphazero-on-a-small-board-game:strength | 354 PDF | The left panel's tick labels ran into each other ("net alonenet + search"); now two lines each. Points read against baselines.csv and testtime.csv |
| 20 | fig:rl:offline-rl:coverage | 370 PDF | 100 points per method read against coverage.csv: 74 fitted-Q failures, the rightmost at 0.987; all 20 full-coverage logs at -8; CQL triangles at -8 everywhere. Legend clear of the points |
| 20 | fig:rl:offline-rl:deep | 373 PDF | Log scale; DQN crosses the dashed 100 between 3,000 (75.7) and 3,500 (136.3), ends at 1,415; CQL ends at 41.87, as deep_dqn.csv and deep_cql.csv. Return is in the caption, not drawn |
| 20 | fig:rl:offline-rl:importance | 376 PDF | Both curves start at 0.098 (H = 1); ordinary 12.26 at 8 and 14.60 at 20, per-decision 3.13 and 3.56, as importance.csv; plateau from about H = 10 |
| 20 | fig:rl:offline-rl:flows | 378 PDF | TikZ. First render: boxes touched in the off-policy and offline panels, the label "once" sat on a box and "deployed after training" crossed its arrow. Panels widened to 5 cm apart, the dashed arrow replaced by a note under the box |
| 21 | fig:rl:exploration-at-scale:sea | 384 PDF | TikZ, N = 6: six arrows on the diagonal from (row 0, col 0) to the dot in column N; grey arrow down from column 0. Caption said "black arrows" for arrows drawn in the theorem colour; now "coloured arrows" |
| 21 | fig:rl:exploration-at-scale:first | 388 PDF | First render: the legend sat on the epsilon-greedy formula line in the top left; moved outside to the right. Read against first_*.csv: count 2,216 at 30, random formula 1.07e9 at 30, epsilon formula leaves the 1e14 top between 10 and 11, measured epsilon 25.2 and 322.8 |
| 21 | fig:rl:exploration-at-scale:visits | 395 PDF | Four 11 x 11 maps, wall drawn at x = 4.5 with the gap at y = 9 (the door). PPO alone and RND leave the bottom right of the right room white; the hash count fills it, as visits_*.csv (goal cell 319 for the count, 0 for PPO and RND, 2 for curiosity) |
| 21 | fig:rl:exploration-at-scale:tv | 397 PDF | 18 points read against tv.csv: count off 1.2--2.0%, on 63.8--65.6%; RND 6.6--10.3% and 14.4--20.3%; curiosity 3.1--4.8% and 43.5--46.3%; dashed line at 4/121. Legend clear of the points |
| 22 | fig:rl:control-as-inference:pgm | 404 PDF | TikZ. States, actions and optimality variables in a chain; the arrows from a_t to O_t bend near s_t but stay readable and end on their nodes |
| 22 | fig:rl:control-as-inference:alpha | 407 PDF | Read against alpha.csv: p(right) falls below one half at the bisected 0.413; the up line and the down-or-left line overlap where their values nearly coincide, said in the caption's reading of the curves |
| 22 | fig:rl:control-as-inference:slip | 410 PDF | First render: the legend sat on the posterior curve; moved to the south east. Re-read after the move: the curve leaves the 1e-30 floor near 0.074 and meets the dashed 0.3 line by 10 |
| 22 | fig:rl:control-as-inference:returns | 412 PDF | First render: the legend covered the crossing; axis narrowed to 8 cm and the legend moved outside right. Re-read: the curves cross at 0.543, fixed-dynamics at -6 on the left, exact inference at -7.942 |
| 23 | fig:rl:multi-task-and-hierarchical-rl:her | 423 PDF | TikZ. First render: the relabel arrow from 1010 ended in empty space and the flip labels touched the arrow heads; boxes spread to 2.2 cm and the arrow now ends on the relabelled line |
| 23 | fig:rl:multi-task-and-hierarchical-rl:bits | 424 PDF | First render: the legend sat on the plain-DQN line between 5 and 8 bits; moved outside right. Read against bits_*.csv: plain 1.00 at 5, 0.064 mean at 8, near 0 at 10 and 15; final 0.568 and future 0.733 at 20, ticks at the seed extremes |
| 23 | fig:rl:multi-task-and-hierarchical-rl:rooms | 428 PDF | First render: the right panel's y label sat on the map and the S overlapped the first arrow; panel moved 2.1 cm right and S given a white ground. Map: 104 open cells, hallway gaps where s07 puts them, arrows lead to the right hallway of the top-left room |
| 23 | fig:rl:multi-task-and-hierarchical-rl:maml | 431 PDF | Read against maml.csv: ten triangles on the true wave, MAML after one step follows it from -5 to 3, the pretrained net's dotted curve stays flat beyond 2; legend outside right |
| 24 | fig:rl:multi-agent-rl-and-self-play:simplex | 440 PDF | First render: the vertex labels rock and paper were clipped by the axis; clip=false. Re-read: the last policy fills the triangle out to the corners, the average stays at the centre dot, (0.33, 0.34, 0.331) at 30,000 |
| 24 | fig:rl:multi-agent-rl-and-self-play:exploit | 446 PDF | Read against exploit_rps.csv and exploit_kuhn.csv: the last iterate climbs towards 2, the averages fall, fictitious play to 0.0042 at 100,000, CFR to 0.0034 at 10,000; legend outside right |
| 24 | fig:rl:multi-agent-rl-and-self-play:coordination | 450 PDF | Read against coordination.csv: independent learners optimal in 100 runs at k = 0 down to 51 at k = -100, the joint table at 100 throughout |
| 24 | fig:rl:multi-agent-rl-and-self-play:psro | 452 PDF | First render: a blank half page after the figure; the paragraph on the 46 strategies moved before it. Re-read: Nash drops to the 1e-3 floor at iteration 45 and stays, uniform near 0.6, self-play near 8 |
| 24 | fig:rl:multi-agent-rl-and-self-play:league | 452 PDF | TikZ. First render: labels overlapped and the self-loop on the main agents was degenerate; redrawn with the exploiters either side, the league box below, and the self-play note inside the main box. Re-read: no overlaps, arrows as the AlphaStar paper describes |
| 25 | fig:rl:rl-theory:plugin | 459 PDF | Two panels. First render: the left legend sat on the 95th-percentile and mean curves; both legends moved below their axes. Read against plugin.csv and horizon.csv: bound and curves parallel at slope -1/2, about 400 apart; reference slopes start at the measured point at horizon 2, measured curve under both |
| 25 | fig:rl:rl-theory:regret | 465 PDF | Read against regret.csv: epsilon-greedy and the Hoeffding bonus overlap at slope 1, the Bernstein curve leaves them after about 3,000 episodes (caption first said 1,000; corrected from the CSV), the scaled bonuses flatten at 2,653 and 82 |
| 25 | fig:rl:rl-theory:lock | 467 PDF | TikZ: right arrows along the chain to +1, every state's wrong actions to the end box; no overlaps |
| 25 | fig:rl:rl-theory:linear | 470 PDF | Read against linear.csv: V* from 1 at the left end, dipping to 0.729, up to 10; best line through Q* loosely along it; fitted line from -0.078 to 2.444 |
| 25 | fig:rl:rl-theory:plugin | 459 PDF | Re-rendered after the legend move: both legends below their axes, no curve covered |
| 26 | fig:rl:project-offline-rl-on-logged-data:pipeline | 475 PDF | TikZ. First render: the caption ran beside the figure (no paragraph break) and the dashed arrow's label sat on the acceptance-test box; \par added, label moved left of the dashed line in two lines, caption's "above the line" made "in the top row". Re-read: no overlaps |
| 26 | fig:rl:project-offline-rl-on-logged-data:logs | 476 PDF | Read against logs.csv: random 0.70 and 0.27 in the first two bins, medium spread over every bin with its peak at 100-199, expert 1.0 at 500; legend clear of the bars |
| 26 | fig:rl:project-offline-rl-on-logged-data:reveal | 482 PDF | Read against reveal_*.csv: cloning 10.0/500/500, naive 237.6/321.8/9.4, CQL 1 233.3/423.9/500, CQL 5 268.8/488.2/500; bars from worst to best seed (CQL 1 medium down to 236.9, naive medium 146.3 to 477.6) |
| 26 | fig:rl:project-offline-rl-on-logged-data:gapfig | 483 PDF | Read against gap_*.csv: five naive-expert points above the diagonal at truth about 9 (31.2 to 96.9), every other point below it near own 23-35 |
| 26 | fig:rl:project-offline-rl-on-logged-data:maze | 486 PDF | First render: the corner's 880 visits washed out every other cell, the cells hid the axis frame and the legend floated between plot and colour bar. Colours capped at 90 (said in the caption), axis on top, legend below. Re-read: logger A's route and B's route visible, cloning ends in the bottom left, CQL reaches the bottom right in 12 moves |
| 17 | fig:rl:alphazero:puct | 306 PDF | Phase C re-render after the chapter's last listing edits and the term links: formulas apart, scores as in exercise 1, no overlap |
| 17 | fig:rl:alphazero:loop | 311 PDF | Phase C re-render: arrow labels clear of the boxes |
| 17 | fig:rl:alphazero:seeds | 313 PDF | Phase C re-render: legend below the left axes, bands and medians as in loop.csv; right panel 18/9/25/5 % medians with their ranges |
| 13 | fig:rl:project-ppo-from-scratch:loop | 234 PDF | TikZ, found unlogged in Phase C. The dashed arrow from the dashboard to the acceptance test ran on a slant; now level. Re-read: no overlaps, labels clear |
