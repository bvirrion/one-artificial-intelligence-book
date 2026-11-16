# Book 14 lab interfaces (append-only; a FROZEN module is never edited, its owner included)

Book 14 (Vision, Robotics and Science) writes these modules with their chapters. A module under a FROZEN heading
stays byte-identical from then on (its sha256 is given); additions go in a new module.

## FROZEN 2026-11-14 23:30: lab/camera.py

sha256 `a3797c8130d8eaac9a23f0ccd32c1c127a482c524496d02e31db81c820cef4c8`. Tests: `code/lab/tests/test_camera.py` (11 tests, under a second).

Conventions: camera frame x right, y down, z forward; `X_c = R X_w + t`; pixel (u, v), u right, v down, origin
at the image's top-left corner, pixel centres at half-integers; world z-up, metres; radial distortion
`x_d = x (1 + k1 r^2 + k2 r^4)` on normalised coordinates; images `(3, H, W)` float32 in [0, 1].

- `intrinsics(f, size) -> K` (3 x 3), principal point at the image centre, `size = (width, height)`.
- `look_at(eye, target, up=(0, 0, 1)) -> (R, t)`; rows of R are right, down, forward. Undefined when looking
  straight along `up`.
- `distort(xy, k)`, `undistort(xy, k, iterations=10)`: normalised `(..., 2)`, `k = (k1, k2)`; undistort is
  Newton on the radius (exact to rounding inside the monotonic range).
- `Camera(K, R, t, size, dist=(0, 0))`
  - `.project(points (n, 3)) -> (uv (n, 2), depth (n,), visible (n,) bool)`; visible = depth > 0 and inside.
  - `.rays(supersample=1) -> (origins (n, 3), dirs (n, 3) unit)`, row-major over pixels (v outer, u inner);
    with s > 1, an `(H s, W s)` grid of sub-pixel centres. Skew in K is ignored here.
- `ring(n, radius, height, target, f, size, start=0.0) -> [Camera]`: n cameras on a horizontal circle, all
  looking at target.
- `Scene(spheres=[(centre, radius, colour, shine)], boxes=[(low, high, colour)], floor=True)`; floor at z = 0,
  checker of 0.5 m squares; one distant light `LIGHT`, sky colour `SKY`.
- `cast(scene, origins, dirs) -> (rgb (n, 3), distance along the ray (n,), inf for sky)`.
- `render(scene, camera, supersample=1) -> (image (3, H, W) float32, depth (H, W) along the optical axis, inf
  for sky)`; supersampling averages s x s rays per pixel; depth is the centre ray's.

## FROZEN 2026-11-15 00:06: lab/detscenes.py

sha256 `0b179be542446d77d07345be7bff4478bfff30bd5a1c76f3e94dcb5f1e581d41`. Tests: `code/lab/tests/test_detscenes.py` (4 tests).

Images `(3, H, W)` float32 in [0, 1]; boxes `(x0, y0, x1, y1)` in pixels around the visible pixels, pixel edges
included; later objects nearer and drawn on top; everything drawn from a seed.

- `SHAPES = ("circle", "square", "triangle", "cross")`, `COLOURS` (red, green, blue, grey), `DEFAULT_COLOURS`.
- `make_scene(seed, size=64, n_objects=(1, 4), radii=(4.0, 12.0), colours=DEFAULT_COLOURS, shapes=SHAPES,
  background_kind="texture", max_overlap=0.3, noise=0.02) -> Scene(image, boxes, labels, masks, depth, meta,
  background)`; ranges inclusive; objects whose boxes overlap a placed one above `max_overlap` (IoU) are redrawn up
  to 50 times, then dropped; `labels` index into `SHAPES`; `masks (n, H, W)` bool, visible pixels; `depth` layer
  seen at each pixel, background 10; `meta` per object: shape, colour, radius, occluded share.
- `make_scenes(n, seed, **knobs)`: scene i is `make_scene(seed * 1_000_003 + i, **knobs)`.
- `images(scenes) -> (n, 3, H, W)`; `box_of(mask)`; `coverage(shape, cx, cy, r, size)`;
  `background(rng, size, kind)` with kind "plain", "texture" or a grey level.
- `make_clip(seed, frames=60, size=64, n_objects=3, motion="constant"|"turns", radius=4.0, speed=(0.8, 1.6),
  colour="red", background_kind="plain", turn_every=15, noise=0.02) -> Clip(frames (F, 3, H, W), boxes (F, n, 4)
  full boxes, centres (F, n, 2), ids (n,), visible (F, n) share not hidden)`; balls bounce off the borders; ball k is
  nearer than ball k - 1.

## FROZEN 2026-11-15 00:06: lab/detection.py

sha256 `aad6039ace98c9d45b6099165c424008c2f39a1ea2dc0dcb4e5df3aed84a9b1f`. Tests: `code/lab/tests/test_detection.py` (7 tests).

Boxes `(x0, y0, x1, y1)`, arrays `(n, 4)`.

- `area(b)`; `iou(a, b) -> (n, m)`, 0 for empty or inverted boxes.
- `nms(boxes, scores, threshold=0.5) -> kept indices` by decreasing score (stable); drops IoU > threshold.
- `match(boxes, scores, gt, threshold=0.5) -> (tp flags, order)`, highest score first, each true box once.
- `average_precision(preds [(boxes, scores)], gts [boxes], threshold=0.5) -> (ap, recall, precision)`, all-points
  rule; NaN when there is no true box.
- `mean_ap(preds [(boxes, scores, labels)], gts [(boxes, labels)], num_classes, threshold=0.5) -> (map, per-class)`,
  mean over classes present in the truth.
- `hungarian(cost) -> (rows, cols)`, scipy's `linear_sum_assignment`.

## FROZEN 2026-11-15 07:55: lab/arm.py

sha256 `0c726d9c67f99000409523c7501d2304ef182a64cca58f94732d3b223f586929`. Tests: `code/lab/tests/test_arm.py` (8 tests).

A planar arm of revolute joints in a vertical plane: x right, y up, gravity along -y; SI units. Angles relative
(q[0] from +x, q[i] from link i - 1); q = 0 stretches the arm along +x. Uniform rods, inertia m l^2 / 12.

- `PlanarArm(lengths=(1.0, 0.8), masses=(1.0, 0.8), damping=0.0, torque_limit=None, gravity=9.81)`; attributes
  `lengths, masses, n, damping, torque_limit, gravity, inertia`.
- `angles(q)` absolute link angles; `joints(q) -> (n + 1, 2)` base, joints, hand; `fk(q) -> (2,)`; `centres(q)`.
- `jacobian(q) -> (2, n)`: column j is the hand's offset from joint j turned by +90 degrees.
- `inverse_dynamics(q, qd, qdd, gravity=True) -> tau (n,)` by recursive Newton-Euler; `mass_matrix(q)`;
  `bias(q, qd)` = Coriolis + centrifugal + gravity; `gravity_torque(q)`.
- `accel(q, qd, tau)`: clips tau to `torque_limit`, subtracts `damping * qd`, solves `M qdd = tau - bias`.
- `step(q, qd, tau, dt, integrator="semi-implicit"|"explicit") -> (q, qd)`; anything else raises ValueError.
- `energy(q, qd)`: kinetic plus potential, potential from the base's height.
- `render(q, size=64, extent=None) -> (3, size, size) float32`: light background, links dark grey, joints blue, hand
  red; base at the centre; extent defaults to 1.1 x reach.

## FROZEN 2026-11-15 10:09: lab/arm_contact.py

sha256 `ead199b108f50b1ff6c4df312564c1f2c96dc491f109826925d1cbfb220c0ff1`. Tests: `code/lab/tests/test_arm_contact.py` (8 tests). Written with ch. 16; used by ch. 17-21.

The arm of `lab/arm.py` (base at the origin, vertical plane, x right, y up) above a table, the line y = table_y, with
one block of width and height `size` on it, sliding along x only. The hand is a disc of radius `hand_radius`
touching the block and the table through penalty springs (k, c); the table holds the block up and resists its
sliding by Coulomb friction, smoothed (`contact="penalty"`: -mu N tanh(v / eps)) or by an impulse clipped to the
cone (`contact="impulse"`, which sticks). SI units.

- `DEFAULT_Q = (0.44, -2.27)`: the hand at about (0.7, -0.35), above the table.
- `reach_torque(arm, q, qd, target, kp=80.0, kd=15.0) -> tau`: J^T (kp (target - fk) - kd J qd) + gravity_torque(q).
- `PushScene(arm=None, table_y=-0.5, size=0.1, block_mass=0.5, mu=0.3, contact="impulse", k=2000.0, c=20.0,
  hand_radius=0.04, dt=0.01, substeps=10, eps=0.01, gravity=9.81, colour=(0.95, 0.6, 0.15))`; the default arm is
  `PlanarArm(damping=0.5)`; an unknown contact raises ValueError. Attributes `q, qd, block_x, block_v, time`
  and the constructor's arguments; property `physics_dt = dt / substeps`.
- `reset(q=DEFAULT_Q, block_x=1.0) -> observation`; `hand() -> (2,)`; `observe() -> r_[q, qd, hand, block_x,
  block_v]` (8 values for two links).
- `step(tau) -> observation`: one control period of `dt` with tau held, in `substeps` physics steps.
- `render(size=64, target=None, extent=None) -> (3, size, size) float32`: `arm.render` plus the table (brown),
  the block (`colour`) and an optional target x on the table (green); extent defaults to 1.1 x reach.
- One block per scene; a chapter that needs several composes scenes or subclasses PushScene in its own code.

## FROZEN 2026-11-15 22:05: lab/molgraphs.py

sha256 `00da9e6d1a9d7d6a3455ec64346bd7ea703f754919fa7b323bbc509c7fbef432`. Tests: `code/lab/tests/test_molgraphs.py` (8 tests). Written with ch. 22; used by ch. 22-30.

Generated molecule-like graphs of heavy atoms C, N, O (valences 4, 3, 2; N and O bonded only to C; the first atom C),
single and double bonds, hydrogens counted on the atoms. Properties are exact, invented functions for teaching, not
measurements of real chemistry; nothing models toxicity or biological activity.

- `Graph(atoms, bonds, positions=None, seed=0)`: `atoms` (n,) of "C", "N", "O"; `bonds` (m, 3) int rows (i, j, order),
  i < j; `.n`; `.positions` (n, 3) in angstroms, relaxed lazily from springs (bonds 1.5, double 1.34, two apart 2.5,
  others pushed beyond 3) with `default_rng([seed, 1])`, or the parent's renumbered for a `permute` copy.
- `make_molecule(seed, n_atoms=None, rings=None)`: 5-15 atoms by default; 0-2 ring closures between atoms 4 or 5 bonds
  apart (one of them C); each bond made double with probability 0.3 where both ends have valence left.
- `make_dataset(n, seed, prop="gap", n_atoms=None) -> (graphs, targets)`: seeds `seed * 1_000_003 + k`.
- `PROPERTIES = {"gap", "rings", "energy"}`: `huckel_gap(g)` (eigenvalues of diag(ONSITE) - A, one electron per atom,
  the gap at k = (n + 1) // 2, units of |beta|; ONSITE C 0, N -0.5, O -1.0), `ring_count(g)` (bonds - atoms + 1),
  `pair_energy(atoms, positions)` (Morse sum over all pairs, depth 1 for like elements and 0.8 otherwise, a 1.5, r0 1.5).
- `hydrogens(g)`, `degree(g)`, `adjacency(g)`, `in_ring(g)`; `features(g) -> (n, 7) float32`: one-hot element (3),
  hydrogens, degree, on a ring, 1 (`FEATURES = 7`), cached on the graph.
- `permute(g, order)`: atom order[k] renamed k.
- `batch(graphs) -> (x (N, 7), edge_index (2, 2E) both directions, batch_index (N,))` as torch tensors;
  `scatter_sum(src, index, n)` via index_add_.
