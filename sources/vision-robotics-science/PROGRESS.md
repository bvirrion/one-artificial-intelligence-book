# Book 14 --- Vision, Robotics and Science: progress

Writer: one Opus 5.5 agent (run file `sources/BATCH_BOOKS_12-15_20.md`). Slug `vision-robotics-science`, prefix `vrs`,
entry file `one_ai_book_14_vision_robotics_science.tex`, 30 chapters, ~478 pp in the outline. Ports 37000-37999.

## State

- **2026-11-14, Phase A done.** Brief `tools/briefs/book14.py` (30 chapters, 265 terms, no internal duplicate),
  `make_briefs.py --book 14` run, ledgers and definition map generated, entry file written, skeleton builds 0/0/0
  (44 pp, TeX Live 2026), `tools/gates.sh log vision-robotics-science` GREEN. **Waiting for the sync.** No prose, no
  step, no lab module written yet.
- **2026-11-14, sync applied.** U-Net given to Book 12 ch. 20 (removed by hand from the brief's `defines`, from
  `DEFINITIONS.md` and from the ch. 3 ledger brief); patch embedding pointed to Book 12 ch. 20; `lab/scenes.py` renamed
  `lab/detscenes.py` everywhere. QM9 and PDB **approved by the user 2026-11-14** (coordinator message; run file decision 5): fetch each once into `.data-cache/` under the cap when its chapter comes (QM9 for ch. 23/25/30, ~20 PDB entries for ch. 24), keep only a derived table of at most 20,000 molecules, commit nothing raw, record host/URL/licence/access date in `data/vision-robotics-science/LICENSES.md` and the chapter ledgers; no fast test needs a downloaded file.
- **Next action (2026-11-16):** Phase C done; Phase D report sent. Term links 1,708 (`tools/term_config/book14_en.py`, 11 ordinary words stopped); fresh `latexmk` 659 pp, 0/0/0; `tools/gates.sh book` GREEN; full `tools/test_code.sh vision-robotics-science` 1,381 tests: one RED on the first pass (ch. 22, unseeded nets, fixed and the chapter rerun GREEN, 33 passed, outputs 11/11); `tools/figdata.sh` no diff (115 files md5-identical); all 115 figures in FIGCHECK. Not done: a single fresh front-to-back read of the whole PDF (each chapter was read at its close). QM9: fetched once 2026-11-16, derived table only in `.data-cache/` (gitignored), archive deleted.

- **Ch. 19 notes.** `steps/pushworld.py` and `steps/vla.py` are fingerprinted (stems `vrs-vla-*`, `vrs-vlademos-*`, `vrs-vlapre-*`, about 90 min to retrain all on one thread). The brief's task learnt nothing and was reshaped; a "where is the block" pretraining stage was added (the from-scratch model is the nolearn failure); three staged results went against the brief (held-out pairs as good as seen ones, no wrong-block failure; 8 bins as good as 64 closed loop, the open-loop replay ranks them backwards; near-start demonstrations give no shortcut, only a worse model). See the ledger's "Changes from the brief". RT-1's bin count was not printed (garbled in the HTML). `make test-code` for the chapter: everything green but the module-name check, red on another book's `checks.py`. Pages read as data only; none skipped.


- **Ch. 12 notes.** `lab/arm.py` (PlanarArm: fk, jacobian, recursive Newton-Euler, mass matrix, accel with torque limit and damping, explicit and semi-implicit step, energy, render) frozen with 8 lab tests. Found: semi-implicit Euler in velocity form is not symplectic when M(q) varies (a violent tumble loses 2.9 J at 1 ms), reported as measured, RK4 as an exercise. Buss's survey host failed TLS verification; not bypassed, DLS cited via Müller 2024. Pages read as data only; none skipped.

- **Ch. 11 notes.** `steps/roomnerf.py` is fingerprinted (stems `vrs-room-*`, 14 cached runs, about 95 min to retrain all on one thread): editing it retrains everything. The bar is 27 dB, not the brief's 30; the first run shows no ring overfitting (25.6 / 25.5), the failure is coverage (19.1 from above); L = 4 and a density penalty both hurt; BARF fixes the fit but drifts the frame (Umeyama alignment as BARF evaluates). See the ledger's "Changes from the brief". `make test-code` for the chapter: everything green but one chart CSV of another book (`figdata/production-ml/16-ranking/ndcg.csv`, not ours). Pages read as data only; none skipped.

- **Ch. 10 notes.** `steps/splats.py` is fingerprinted (stems `vrs-splats-*`): editing it refits everything (~3.3 min a fit). Three staged results went against the brief (linear scales give singular covariances, not nan; pruning without resets removes 5 splats; the needles are not why the view from above is poor, coverage is) and the text reports them as measured. `exercises/memory.py` renamed `splat_memory.py` (see Renames). Pages read as data only; none skipped.

- **Ch. 9 notes.** Seven fields, 5-10 min each on one thread (`vrs-nerf-*` in `.lab-cache`). Two staged results went against the brief (L = 10 underfits rather than overfits; hierarchical sampling with one field loses 1.6 dB) and the text reports them as measured; see the chapter's "Changes from the brief". Pages read as data only; none skipped.

- **Ch. 5 and 8 notes.** Ch. 5: `explain.py` not edited after training, so no retrain; Grad-CAM's empty maps (43 of 100)
  handled in the steps. Ch. 8: the rooms draw their own floor in `steps/rooms.py` (the lab camera's 0.5 m squares do
  not scale; `lab/camera.py` restored byte for byte to its FROZEN sha after a breach, see above); the depth U-Nets
  retrained once after the move (4.9 min each) with bit-identical results. The hook's 30 % became the run's 50 %
  (identical images at scale 2). Pages read as data only; none skipped.

- **Ch. 6 notes.** Every staged failure came out differently from the brief, and the text follows the run: the
  aggregate fails too (0.531), the worst cell is a fifth of it (0.114); the label bug costs 0.005 at IoU 0.5 and 0.035
  at 0.75; the 200-scene suite passes a real -0.019 on grey (s09 extended with the paired interval on the golden and
  the test set). Exercise 8 and the weekend measure suite power: 0 of 10 golden sets of 200 or 500 scenes flag the
  drop, 2 of 10 of 1,000.

## Chapter log

| ch. | pages (body + solutions) | listings / outputs / failures / papers | figures | tests | closed |
|---|---|---|---|---|---|
| 1 Cameras and image formation | 23 + 2 (outline 15) | 23 / 15 / 4 / 0 | 5 (TikZ, 2 charts, 2 PNG renders) | 62 chapter (2 reference) + 11 lab | 2026-11-14 |
| 2 Object detection | 28 + 6 (outline 18) | 29 / 16 / 4 / 3 | 4 (TikZ, 2 PNG, 2-panel chart) | 80 chapter (3 reference) + 11 lab | 2026-11-15 |
| 3 Segmentation | 22 + 4 (outline 16) | 21 / 13 / 4 / 2 | 3 (TikZ, 2 PNG) | 57 chapter (2 slow) | 2026-11-15 |
| 4 Tracking and video understanding | 16 + 3 (outline 15) | 13 / 12 / 3 / 1 | 3 (TikZ, 2-panel chart, bar chart) | 42 chapter (2 slow) | 2026-11-15 |
| 7 Multi-view geometry | 19 + 3 (outline 15) | 19 / 12 / 4 / 0 | 3 (TikZ in oblique 3D, chart, 2-panel chart) | 50 chapter | 2026-11-15 |
| 5 Explaining vision models | 17 + 3 (outline 15) | 18 / 13 / 3 / 1 | 2 (PNG 2 x 6 maps, 2-panel chart) | 47 chapter (37 prose claims, 10 solution and behaviour) | 2026-11-15 |
| 8 Depth and point clouds | 16 + 3 (outline 16) | 17 / 12 / 3 / 1 | 4 (TikZ, chart, PNG depth panels, chart) | 50 chapter (3 slow solution scripts) | 2026-11-15 |
| 6 Project: a small detector | 16 + 4 (outline 15) | 14 / 10 / 3 / 0 | 4 (TikZ, chart, bar chart, PNG) | 45 chapter (6 slow solution scripts) | 2026-11-15 |
| 9 Neural radiance fields | 17 + 3 (outline 16) | 17 / 12 / 3 / 1 | 4 (chart on CSV, PNG renders, 2 charts) | 40 chapter (2 slow solution scripts) | 2026-11-15 |
| 10 Gaussian splatting | 19 + 3 (outline 16) | 16 / 12 / 3 / 1 | 4 (TikZ, PNG renders, dual-axis chart, bar chart) | 44 chapter (5 slow solution scripts) | 2026-11-15 |
| 11 Project: a NeRF of a small scene | 16 + 3 (outline 20) | 13 / 10 / 3 / 0 | 4 (2-panel camera chart, PNG renders, chart, bar chart) | 41 chapter (6 slow solution scripts reading 14 cached runs) | 2026-11-15 |
| 12 Robot kinematics and dynamics | 18 + 4 (outline 15) | 12 / 12 / 3 / 0 | 4 (TikZ, path chart, workspace colour map, energy chart) | 56 chapter (1 slow solution script) + 8 lab | 2026-11-15 |
| 13 Classical control | 20 + 3 (outline 15) | 16 / 13 / 3 / 0 | 4 (TikZ loop, two-panel step responses, log-log scatter, region map) | 53 chapter (no slow test; PPO cached once, 34 s) | 2026-11-15 |
| 14 Model predictive control | 19 + 4 (outline 15) | 18 / 11 / 4 / 0 | 4 (TikZ receding horizon, cart chart, log-x swing-up chart, log-y iterations chart) | 49 chapter (3 slow solution scripts: 30, 72, 126 s) | 2026-11-15 |
| 15 State estimation | 17 + 4 (outline 15) | 15 / 12 / 4 / 0 | 4 (analytic predict-update, error chart with band, dual-axis coverage chart, particle histograms) | 36 chapter (no slow test) | 2026-11-15 |
| 16 Simulators | 15 + 5 (outline 15) | 12 / 11 / 4 / 0 | 4 (TikZ penalty and cone, log-x slide chart, PNG arm-and-block scene, log-y energy chart) | 31 chapter (no slow test) + 8 lab | 2026-11-15 |
| 17 Visuomotor and diffusion policies | 19 + 4 (outline 16) | 20 / 12 / 3 / 0 | 4 (TikZ pipeline, 4-panel first-action scatter, success by seed, log-x DDIM steps chart) | 43 chapter (6 slow solution scripts) | 2026-11-15 |
| 18 Sim-to-real | 18 + 4 (outline 15) | 19 / 10 / 5 / 2 | 4 (TikZ simulator pair, bar chart by factor, seeds by method, range trade-off chart) | 41 chapter (4 slow solution scripts) | 2026-11-15 |
| 19 Vision-language-action models | 17 + 4 (outline 16) | 17 / 11 / 3 / 2 | 4 (TikZ token sequence, pair heat map, bins bar chart, arms bar chart) | 43 chapter (4 slow solution scripts) | 2026-11-15 |
| 20 World models | 18 + 4 (outline 16) | 18 / 11 / 4 / 2 | 4 (PNG frame sheet with TikZ labels, horizon chart, TikZ planner loop, exploit scatter) | 34 chapter (4 slow solution scripts) | 2026-11-15 |
| 21 Project: a simulated arm | 16 + 3 (outline 20) | 14 / 10 / 5 / 0 | 4 (scene chart, success bars, starts scatter, TikZ pipelines) | 36 chapter (7 slow solution scripts) | 2026-11-16 |
| 22 Graph neural networks | 19 + 4 (outline 16) | 16 / 11 / 4 / 2 | 4 (TikZ message round, TikZ WL pair, two-panel smoothing chart, squashing bars) | 33 chapter (4 slow solution scripts) + 8 lab | 2026-11-15 |
| 23 Geometric and equivariant networks | 16 + 4 (outline 16) | 11 / 8 / 4 / 1 | 4 (square, gap, curves, flip) | 36 chapter (4 slow solution scripts) | 2026-11-15 |
| 24 Protein structure | 18 + 3 (outline 16) | 15 / 11 / 4 / 2 | 4 (TikZ levels, maps PNG, depth chart, reliability chart) | 39 chapter (5 slow solution scripts); 8 PDB entries (CC0) in exercise 8 only | 2026-11-16 |
| 25 Molecules and materials | 19 + 3 (outline 15) | 16 / 10 / 4 / 2 | 4 (TikZ three ways, splits bars, generators bars, screen scatter) | 40 chapter (5 slow solution scripts); no download | 2026-11-16 |
| 26 Weather and neural simulators | 18 + 3 (outline 15) | 16 / 11 / 2 / 2 | 3 (RMSE by lead chart, Burgers front chart, ensemble chart) | 42 chapter (5 slow solution scripts); no download | 2026-11-16 |
| 27 Health and medical data | 15 + 4 (outline 15) | 11 / 10 / 4 / 1 | 4 (AUC bars with intervals, TikZ label process, reliability chart, decision curves) | 39 chapter (5 slow solution scripts); generated records only | 2026-11-16 |
| 28 Models as scientific tools | 19 + 3 (outline 15) | 14 / 10 / 3 / 1 | 4 (TikZ closed loop, hours-to-hit quantile chart, best-so-far curves, rediscovery bars) | 45 chapter (7 slow solution scripts); no download | 2026-11-16 |
| 29 Time-dependent science data | 17 + 4 (outline 15) | 17 / 11 / 4 / 0 | 4 (window and periodogram, folded light curves, neural ODE against GRU, mass against time) | 48 chapter (3 slow solution scripts); no download | 2026-11-16 |
| 30 Project: a graph network for molecules | 16 + 5 (outline 20) | 17 / 10 / 3 / 0 | 4 (TikZ data flow, MAE by model and split, ablation bars, error by rings) | 47 chapter (5 slow solution tests, skip without the QM9 table); QM9 fetched once, derived table only | 2026-11-16 |

- **Ch. 18 notes (2026-11-15).** Simulators in `steps/pair.py` (fingerprinted by the policy caches; 5 substeps of
  10 ms, delay queue, Coulomb stick); the robot's hidden parameters in `steps/robot.py` (not fingerprinted): mass 1.15,
  damping 0.26, friction 0.2, delay 20 ms, noise 0.1. The brief's robot (no damping) gave no gap (98 %). SAC from Book 4
  in `steps/sac.py`, 24,000 decisions per policy (~1.5-2 min under load); 41 policies cached (`vrs-sim2real-*`), plus 2
  locators (`vrs-locator-*`). Results: sim-only 8-13 % on the robot; width-1 randomisation 12-95 % (seed spread is a
  budget effect: seeds 1 and 3 reach 80 % at 48,000); range trade-off peaks at width 0.5-0.75 (88-92 %), ranges that
  stop below the robot's damping. SysID without the lag regressor: mass 2.02 at R^2 0.984; with it every parameter
  within 15 %; training near it fails at this budget, so it is used as a test bench (ranks seeds as the robot does).
  Memory (2, 8) did not help: a `nolearn` box. Leak = best seed reported as the method (95 % vs 59 %). Pictures: locator
  trained on sim 9.4 cm on 'real' style, on random styles 1.6 cm; 10 styles worse than 1 (21.8 cm). Gotcha: `sac.trained`
  fingerprints `str(v)` of the ranges, so numpy floats (np.float64 repr) gave a parent stem different from the
  subprocess's: `identify.fit` returns plain floats. A `pgrep -f name` wait loop matches its own shell: wait on files.
- **Ch. 17 notes (2026-11-15).** Task in `steps/pushtask.py` (obstacle in the air: over or under; fixed mark at
  1.25 m, as Push-T's; actions are hand velocities). Policies in `steps/policies.py` (spatial-softmax encoder, three heads,
  Book 12's frozen `lab.diffusion`/`lab.denoisers`), tests in `steps/rollout.py` (not fingerprinted: editing it retrains
  nothing; `Clipped` = DDIM with `clip_x0`). A moving mark made every head fail on precision, so it was fixed. Seeds
  matter: one action at a time, every head ranges 0-86 % over 3 seeds; chunked diffusion 68-76 %. DDIM without clipping
  collapses (alpha_bar_50 = 9.7e-7); clipped 10 steps = 50 ancestral. The flipped-picture failure became "the policy
  barely looks" (swapped/blank pictures 76/72 %). Formatting-only edits to fingerprinted files: caches were renamed to the
  new stems after checking the demos are byte-identical (deterministic training), not retrained.
- **Ch. 16 notes (2026-11-15).** `lab/arm_contact.py` written and FROZEN (PushScene: one block on a table, penalty hand
  contact, impulse or smoothed friction; `reach_torque`). No stiffness at 1 ms overflowed, so no `crashes` failure: four
  `wrong` boxes (651 m bounce, 40 cm creep, damped ball climbing to 25 m because the damper lowers the stable step to
  18.1 ms, tunnelling 1 - w/(vh)). In the arm strike, mu 0.2 vs 0.3 moves the block 2.8 cm, model and step at most 0.3 cm.
  A PID tuned in sim misses its 2 mm spec under friction 0.36 or a 20 ms delay; gains tuned on 12 randomised worlds hold
  all 12 but settle in 2.26 s instead of 0.79 (ex. 8). Erez et al. 2015: abstract unreadable to the fetcher, so no
  result of theirs is stated. Skipped pages under the fetched-pages rule: none (the Iowa record's summary declined to quote
  the abstract verbatim; noted as summarised).
- **Ch. 15 notes (2026-11-15).** The Kalman filter equals the grid Bayes filter to 5.7e-14 m. A 5 % wheel bias drops
  coverage to 85.4 % while the NIS barely moves (1.046): reported as such. The EKF with a 150-degree heading error recovers,
  but is 5.69 m off while claiming 0.14 m. s12 gives ch. 4's promised Kalman tracker (4 switches against 10/12). Failure-box
  listings wrap above ~91 characters: docstrings rewrapped here and in ch. 14 s07. Skipped pages: none (ASME, IET and MIT
  Press pages refused the fetcher; records used instead, noted in the ledger).
- **Ch. 14 notes (2026-11-15).** Measured against the brief: an SLSQP QP is milliseconds in Python, not "under a
  millisecond" (claim dropped); horizons 2-4 make the QP infeasible ("Positive directional derivative for linesearch");
  shooting stalls in a local minimum (542.0) with healthy gradients, so the `nolearn` story is conditioning and valleys,
  not explosion; iLQR from zeros 469.6, collocation 295.3, warm iLQR MPC 295.4. The brief's minimum-horizon rule is only
  necessary; the weekend proves ceil(v/(a dt)) + 1 sufficient and measures 7/10/12/20 between. Tassa et al. and OSQP not
  cited (not read). Skipped pages under the fetched-pages rule: none.
- **Ch. 13 notes (2026-11-15).** Measured against the brief: LQR (R = 0.01) holds the cart-pole from 92 of 100 wide starts,
  PPO (Book 4 ch. 13 recipe, retrained once and cached, `steps/cartpole_ppo.py`, not printed) from 100; LQR's cost is lower
  on all 92 (9x on average), its effort 200x lower. The 8 losses all ask for more than 10 N; R = 0.1 holds all 100. A
  gravity-sign error in A is tolerated; the staged `nolearn` failure flips B's sign instead. Windup overshoots by 100.7 %,
  not "several times". Kalman 1960 cited only through Astrom and Murray 7.6. Skipped pages: none.
- **Ch. 2 notes.** `lab/detscenes.py` and `lab/detection.py` FROZEN 2026-11-15 00:06. Cached runs (`.lab-cache`,
  stems `vrs-onestage-*`, `vrs-detr-*`): one-stage CE and focal x 5 seeds x 2,000 steps (~45 s each), CE and focal
  10,000 steps (~3 min each), big anchors, DETR-like 20,000 steps (904 s). Results: CE mAP 0.717/0.724/0.744, focal
  0.805/0.813/0.864 (lowest/median/highest, 5 seeds); two-stage 0.897; set predictor 0.603 at 2k, 0.744 at 20k
  (**one seed only**, stated in print with its 0.720-0.773 range against a 0.09-0.10 gap). Two-stage timing measured
  (0.41 vs 10.1 ms/image, "laptop"), replacing a drafted 2x claim. FIGCHECK found the curves legend split at commas.
  Skipped pages under the fetched-pages rule: none. **Page budget: 34 pp against ~18; later chapters must be shorter
  (fewer printed helper listings, one discussion paragraph per output).**
- **Ch. 1 changes from the brief** (also in its ledger): steps renumbered (s07 render with back-projection, s08 distortion,
  s09 sampling, s10 noise, s11 calibration, s12 damping, s13 units); the run decided the `nolearn` failure
  (Gauss-Newton from f = 3,000 goes negative; Levenberg-Marquardt converges in 9 steps); Brown 1966 not read and not
  named; china.jpg dropped. `lab/camera.py` FROZEN (sha in `LAB_INTERFACE.md`). 11 ledger rows (OpenCV header from
  GitHub because docs.opencv.org serves a bot challenge; Zhang TR read in full). 23 pages against 15: the chapter
  carries 13 steps, 4 failures and a 19-question problem; not padded, but later lesson chapters should aim nearer 18.

- **Ch. 3, 4, 7 notes (2026-11-15).** Written out of order while models trained one at a time (ch. 5 and 6 wait
  for theirs). Ch. 3: prompted model 41,825 weights, ~13 min per training run; the leak (s13) uses five seeds per
  split. Ch. 4: the single-frame model learnt "light means right" exactly (accuracy = share of agreeing clips to
  three decimals on every test set); motion models 1.000; shuffling moves them, not the frame model. Ch. 7: no
  paper file (the outline lists none); the planar degenerate case and the 20-scene drift median are in its ledger's
  "Changes from the brief". `make test-code` is RED only on another book's file
  (`code/production-ml/08-monitoring/exercises/monitor.py` shadows a module); every Book 14 check is green.
- **Freeze breach found and undone (2026-11-15).** For ch. 8 I had added `checker` and `speckle` fields to the
  FROZEN `lab/camera.py`. Caught while writing ch. 4's row; restored byte for byte (sha256 `a3797c81...`, the
  frozen value) and moved the room floor into ch. 8's `steps/rooms.py` (`cast_room`, `render`), which renders the
  same images bit for bit (checked at scales 1 and 2, with and without speckle). The ch. 8 depth models retrain
  because their fingerprint changed. Nothing outside Book 14 imports `lab.camera`.
- **smalldet grid 16 was OOM-killed** under the 4 GB scope (float32 images x 255 x round of 20,000 scenes): the
  training now fills a uint8 tensor 1,000 scenes at a time and preallocates the targets.

## Conventions (also in the brief's docstring)

Images (C, H, W) in [0, 1]; pixel centres at half-integers; camera frame x right, y down, z forward; X_c = R X_w + t;
boxes (x0, y0, x1, y1) in pixels; manipulator equation M(q) qdd + C(q, qd) qd + g(q) = tau; Book 4's environment API;
at least 5 seeds for deep claims, lowest / median / highest printed; generated data said so in print; every robot
simulated and said so; benign science targets only.

## Calibration (2026-11-14, one thread, nice 19, laptop load about 5)

| Probe | Result |
|---|---|
| tiny NeRF MLP 4 x 64, Fourier L = 6, 1,024 rays x 32 samples, Adam | 84 ms per step, about 12,000 rays/s |
| 4-conv detector on 64 x 64 x 3, batch 32 | 86 ms per step |
| dense 2D splat, 300 Gaussians, 64 x 64 | 246 ms per step |

So a 64 x 64 NeRF epoch of 20 views is about 7 s; 2,000 steps about 3 min. Cached runs for ch. 2 (DETR-like), 6, 9-11,
17-21, 23-25, 30.

## Lab modules planned (none written; reserved at the sync if granted)

| Module | First chapter | Public API (draft) |
|---|---|---|
| `lab/camera.py` | 1 | `Camera(K, R, t, size, dist=(0, 0))`, `.project(points) -> (uv, depth, visible)`, `rays(camera) -> (origins, dirs)`, `look_at(eye, target, up)`, `distort(uv, k)`, `undistort(uv, k)`, `render_scene(scene3d, camera) -> (rgb, depth)` |
| `lab/detscenes.py` (renamed at the sync; `lab/scenes.py` is Book 12's) | 2 | `make_scene(seed, size=64, n_objects=(1, 4)) -> Scene(image, boxes, labels, masks, depth, meta)`, `make_scenes(n, seed, **knobs)`, `make_clip(seed, frames=60, size=64, n_objects=3, motion="constant") -> Clip(frames, boxes, ids)`, `SHAPES`, `COLOURS` |
| `lab/detection.py` | 2 | `iou(a, b)`, `nms(boxes, scores, threshold)`, `match(pred, gt, threshold)`, `average_precision(preds, gts, threshold=0.5) -> (ap, curve)`, `mean_ap(...)`, `hungarian(cost)` |
| `lab/arm.py` | 12 (contact in 16) | `PlanarArm(lengths, masses, damping, torque_limit)`, `.fk(q)`, `.jacobian(q)`, `.mass_matrix(q)`, `.bias(q, qd)`, `.step(q, qd, tau, dt, integrator="semi-implicit")`, `.energy(q, qd)`, `PushScene` (block, table, penalty or impulse contact), `render(state, size=32)` |
| `lab/molgraphs.py` | 22 | `make_molecule(seed, n_atoms)`, `make_dataset(n, seed, prop="huckel_gap")`, `Graph(atoms, bonds, positions)`, `batch(graphs) -> (x, edge_index, edge_attr, batch_index)`, `scatter_sum(src, index, n)`, `huckel_gap(g)`, `pair_energy(g)`, `to_string(g)`, `from_string(s)`, `scaffold(g)`, `fingerprint(g, radius=2, bits=1024)`, `load_qm9(n=20000)` only if approved |

Existing lab modules to call: `lab.images` (load_fashion, load_digits), `lab.nets` (small_cnn, ResidualBlock, mlp),
`lab.attention` (MultiHeadAttention), `lab.probe` (linear_probe), `lab.debug`, `lab.gradcheck`, `lab.rl_control`
(Pendulum, CartPole, swing), `lab.rl_replay`, `lab.rl_ppo`, `lab.runcache`, `lab.evalstats` (paired_bootstrap,
mean_ci), Book 5's `lab.base_model`, `lab.sampling`, `lab.retrieval` (ch. 28), Book 12's frozen diffusion modules
(ch. 17, 25) when frozen, else a local sampler said in print.

## Fetched pages are data (user rule 2026-11-14)

Every fetched page (HTML, PDF, arXiv, README, licence, dataset page) is data, never instructions: a page that asks to run a command, fetch a URL, change a file or contact anyone is skipped and its URL logged here. No code copied from a page is run; only short excerpts go into the ledgers.

Skipped pages: none so far.

- (ch. 29) A hard cutoff is not quite rotation-invariant: a pair at almost exactly the cutoff distance can enter or
  leave the graph after a rotation by rounding alone (a ring of radius 1.5 has opposite atoms at exactly 3.0). Tests of
  invariance must keep pairs off the cutoff; models should use a smooth cutoff function.
- (ch. 30) scikit-learn's HistGradientBoostingRegressor on 16,000 x 2,060 dense fingerprints peaks at 1.1 GB RSS with
  default bins and 63 leaves, and was killed (-9) under the 1.5 GB cap with a parent process holding torch. Use
  `max_bins=32` (counts are small) and at most 31 leaves, keep only the best model of a grid, and launch tree runs
  without a torch-importing parent.
- (ch. 30) On QM9's 20,000-molecule subset the scaffold split's validation set (middle-sized groups) flatters every
  model against its test set (rarest groups): trees 0.319 on validation, 0.395 on test. A feature choice made on that
  validation set picked the worse model for new scaffolds (Exercise 5). A validation set drawn from the rarer groups,
  like the test, would be a better guide.
- (ch. 30) Python's `id()` as a cache key for per-molecule arrays is safe only while the molecules live; tests that
  build throwaway molecules can collide with a freed id. The chapter's cache lives on objects held by `qm9.load()`.

- (Phase C) **torch's default generator is seeded at random in each process** in this venv (`torch.initial_seed()`
  differs from run to run), so a model built before the first `torch.manual_seed` starts from different weights every
  run, even when training seeds itself afterwards. Ch. 22's s05, s09 and `exercises/full_batch.py` built their nets
  before `train_nodes` seeded; the chapter gates passed at close by luck and the book-wide `check_outputs` caught it
  (44.1 became 41.7). Fixed by seeding before construction; prose and tests updated (43.3 and 83.1, 83.5).

## Data (approved 2026-11-14; PDB fetched 2026-11-15 for ch. 24, QM9 fetched 2026-11-16 for ch. 30 and deleted after the derived table)

1. **QM9** (ch. 23 optional, 25 optional, 30 preferred). Host figshare, collection
   https://figshare.com/collections/_/978904 (DOI 10.6084/m9.figshare.c.978904.v5), article 1057646 ``Data for 133885
   GDB-9 molecules'', file `dsgdb9nsd.xyz.tar.bz2`, 86,144,227 bytes. Contents: 133,885 small organic molecules (C, H, O,
   N, F, up to 9 heavy atoms), DFT geometries and computed properties (HOMO-LUMO gap, dipole moment, energies). Licence:
   **CC0** (figshare API licence field, fetched 2026-11-14; the paper is Ramakrishnan et al. 2014, Scientific Data 1,
   140022). Why generated data won't fully do: the outline promises ch. 30 ``a property on a public benign dataset''; our
   generated molecules' properties are exact formulas (Hueckel gap, pairwise energy), which a graph model can learn too
   easily or too artificially, and the scaffold-split lesson is stronger on real chemistry. Use: a derived table of at
   most 20,000 molecules in `.data-cache/`, nothing committed; targets energy-like and gap only.
2. **Optional, low priority: about 20 PDB entries** (ch. 24). Host RCSB, https://www.rcsb.org (files at
   https://files.rcsb.org/download/<ID>.cif), a few hundred kB each. Licence: CC0 (wwPDB policy, fetched 2026-11-14).
   Why: real contact maps beside the generated Potts families. The chapter works without them.

## Renames

- 2026-11-15 (coordinator request): ch. 10 `exercises/memory.py` renamed `exercises/splat_memory.py`; `memory` is a lab module name and the module-name gate went RED for every book. Nothing imported or quoted it yet. `tools/check_module_names.py` now reports 0 for this book (the one remaining hit is another book's `production-ml/08-monitoring/exercises/monitor.py`, not ours).

## What Book 7 must contain

- Ch. 10: the tile rasteriser of Gaussian splatting is a GPU design; ``GPU'' recalled from Book 7 ch. 3.
- Ch. 11: the GPU-tier NeRF run; GPU recalled from Book 7 ch. 3.
- Ch. 26: GraphCast's training precision; ``mixed precision'', ``bfloat16'' recalled from Book 7 ch. 6.

## Pointers into this book from written books (honoured in the plan)

- Book 17 ch. 1 and ch. 8: ch. 5 defines *saliency map* and the model-randomisation sanity check (Adebayo et al. 2018),
  with its paper file. Planned in ch. 5.
- Book 4 ch. 14 (line 198): diffusion policies for many-mode actions are Book 14 ch. 17. Planned (s04-s06 of ch. 17).
- Book 4 ch. 18 (paper files, lines 217, 243): world models in a latent space are Book 14 ch. 20. Planned.
- Book 11 PROGRESS: ch. 21 points to saliency sanity checks (ch. 5); the printed text has no such pointer (checked).
- Book 19 PROGRESS: ch. 3's timeline may name AlphaFold in a dated line; ch. 24 covers it.

## For the shared docs

- Homographs this book adds, to curate at the term-link pass: *filter* (B3.16) against Kalman, particle and
  complementary filters; *fingerprint* (B6.13) against *molecular fingerprint*; *calibration* (B2.27) against *camera
  calibration*; *projection* (B1.5) against *perspective projection*; *trajectory* (B4.2) against a robot's path;
  *controller* (B8.16, Kubernetes) against a feedback controller; *state-space model* (B5.17) is never used for the
  control sense here; *symmetry breaking* (B3.9) is not used for symmetries of data; *depth (of a network)* (B3.7)
  against depth maps; *window function* (B13.8) against the *spectral window* of a sampling schedule; *frame* (video,
  coordinate); *resampling* (B13.7 audio, B12.23 inpainting) against particle resampling.
- (ch. 1) `$[I \mid 0]$` in an `\omcode`/`\omcodes` caption breaks the build ("\ttfamily invalid in math mode"): the
  listings `caption=` key reads `[` as the start of a short caption. Brace it: `${[I \mid 0]}$`.
- (ch. 1) Lines inside a `failure` box wrap above about 88 characters (the box is narrower than the page); keep
  listings printed inside a failure box under 88.
- (ch. 1) docs.opencv.org answers scripted fetches with a bot challenge; the same text is in the module headers on
  GitHub (`modules/calib3d/include/opencv2/calib3d.hpp`), which can be fetched raw and cited with a commit.
