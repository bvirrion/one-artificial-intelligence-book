# Book 12 lab interfaces (append-only; a FROZEN module is never edited, its owner included)

Written by Book 12's lab stint. A module under a FROZEN heading stays byte-identical from then on (its sha256 is
given); additions go in a new module, and a defect goes to the main session.

Tests: `code/lab/tests/test_diffusion.py`, `test_flowmatch.py`, `test_denoisers.py`, `test_gentrain.py`,
`test_vae.py`: 87 tests, about 5 s at one thread. They check against exact answers, never "a tiny run learned":
- a Gaussian data set whose optimal denoiser (eps, x0 and v) and optimal flow velocity are closed forms, so DDPM,
  DDIM, DDIM inversion and the four ODE methods are checked against known maps;
- the Gaussian KL against Monte Carlo, and the importance-weighted bound against a linear Gaussian model whose
  log-likelihood is exact.
Each family has mutant tests: a broken copy (no square roots in q_sample, alpha in place of alpha_bar, the ODE run
the wrong way, a flipped velocity, a wrong patch permute, the global generator in a loop, a missing log k) that
the same check catches.

## Conventions shared by all five modules (sync decision 2)

- Any tensor shape: points `(B, D)`, images and latents `(B, C, H, W)`, clips `(B, F, C, H, W)`, sequences and
  mels `(B, C, L)`. Per-example numbers broadcast over the trailing axes.
- The model is called `model(x, t, cond=None)` and returns a tensor shaped like `x`. `t` is a float32 tensor
  `(B,)` in [0, 1], **t = 0 the data, t = 1 the noise**. A discrete diffusion step k in 0..T reaches the model
  as `t = k / T`.
- Every random draw comes from a `torch.Generator` passed in. Building a model draws its weights from its own
  `seed` and leaves the global random state unchanged. No diffusion or flow function builds a network.
- One kind of condition per model, fixed when built:
  `num_classes > 0` (cond: long `(B,)`; id `num_classes` = no class),
  `cond_dim > 0` (cond: float `(B, cond_dim)`; zeros = no condition),
  `context_dim > 0` (cond: `Context(tokens (B, L, context_dim), mask (B, L) bool, True = real)`, read by
  cross-attention, which always also sees a learned null token, so a fully masked context gives no NaN).
  `model.null_cond(n)` returns the "no condition" value.
- Measured at one thread, batch 64, one train step (diffusion loss, Adam), 2026-11-14 on a loaded laptop:
  `UNet(1, base=32)` (0.56 M parameters) 229 ms at 16x16, 912 ms at 28x28; `UNet(4, base=32)` at 4x8x8
  63 ms; `DiT(4, 8)` (d=128, 4 layers, patch 2; 1.28 M) at 4x8x8 87 ms.

## FROZEN 2026-11-14 22:45: lab/denoisers.py

sha256 76401dd6407a087369c6a1f18838e4a4cf9246513e1553711aebd806ee08d6ef

```python
Context(tokens, mask)                                   # NamedTuple; mask True where a token is real
time_embedding(t, dim, scale=1000.0, max_period=10000.0) -> (B, dim)   # sin half, then cos half, of scale*t
drop_cond(cond, null, drop) -> cond                     # rows where drop (B,) is True get null; a Context is
                                                        # dropped by zeroing its tokens and its mask (null unused)
take(cond, idx)                                         # rows of a tensor, a Context or None
MLPDenoiser(dim, width=256, depth=4, time_dim=64, num_classes=0, cond_dim=0, seed=0)
    # x (B, *s) with prod(s) = dim; residual SiLU blocks, the time+condition embedding added in each block
UNet(in_channels, out_channels=None, base=32, mults=(1, 2), blocks=1, attention=(False, True), dims=2,
     groups=8, time_dim=None, num_classes=0, cond_dim=0, context_dim=0, heads=4, seed=0)
    # dims=2: (B, C, H, W); dims=1: (B, C, L); a clip (B, F, C, H, W) is denoised frame by frame (frames folded
    # into the batch, t and cond repeated). ResBlocks: GroupNorm(gcd(groups, ch)), FiLM scale-shift from the
    # embedding (width 4*base). Strided-conv down, nearest-upsample+conv up (no transposed convolution),
    # concatenated skips, self-attention (and cross-attention with a Context) at the levels flagged and in the
    # middle. Sizes not a multiple of 2**(levels-1) are zero-padded and cropped back. Output conv starts at 0.
DiT(in_channels, size, patch=2, d=128, heads=4, layers=4, mlp_ratio=4, dims=2, num_classes=0, cond_dim=0,
    context_dim=0, out_channels=None, ada_zero=True, frames=1, time_dim=256, seed=0)
    # size: int (square, or L when dims=1) or (H, W). Learned position embedding; frames>1 takes clips
    # (B, F, C, H, W) as F*N tokens with a learned frame embedding added. Time + class/vector condition set
    # adaLN; a Context is read by cross-attention after self-attention. Final adaLN and output layer start at 0.
DiTBlock(d, heads, cond_dim, context_dim=0, mlp_ratio=4, ada_zero=True)  .forward(x (B,N,d), c (B,cond_dim),
    context=None)   # ada_zero: the 6*d modulation starts at 0, so the block starts as the identity;
                    # ada_zero=False: gates fixed at 1
CrossAttention(d, context_dim, heads)  .forward(x, context)   # null key always allowed
patchify(x, p) -> (B, N, C*p**dims);  unpatchify(tokens, p, C, size)   # size (H, W) or (L,); row-major patches
modulate(x, shift, scale) = x * (1 + scale) + shift
```

## FROZEN 2026-11-14 22:45: lab/diffusion.py

sha256 85f9f34ca85676250c763e50d4badf17561e089d8219f6ce4c1c8e71ba9d60b2

```python
TARGETS = ("eps", "x0", "v")                            # v = sqrt(ab) eps - sqrt(1 - ab) x0
Schedule(betas)        # frozen dataclass; betas (T+1,) float64, betas[0] = 0; every array indexed by k = 0..T
    .T  .alphas  .alpha_bar (alpha_bar[0] = 1)  .snr() = ab / (1 - ab)   (inf at k = 0)
linear_schedule(T=1000, beta_1=1e-4, beta_T=0.02)       # alpha_bar[T] = 4.04e-5 at the defaults
cosine_schedule(T=1000, s=0.008, max_beta=0.999)
schedule_from_alpha_bar(alpha_bar_1_to_T)
zero_terminal_snr(schedule)                             # alpha_bar[T] = 0, alpha_bar[1] kept; use target v or x0
k_to_t(k, T) -> float32 k / T
q_sample(schedule, x0, k, noise)                        # k long (B,)
target_of(schedule, x0, k, noise, target);  v_target(schedule, x0, k, noise)
predict_x0(schedule, x, k, out, target);  predict_eps(schedule, x, k, out, target)   # ValueError where undefined
diffusion_loss(model, schedule, x0, generator, cond=None, target="eps", p_uncond=0.0, null_cond=None,
               weight=None, k=None, noise=None, reduction="mean"|"none")
    # draws in this order: k ~ U{1..T}, noise, the dropout mask (rows get null_cond or model.null_cond(B));
    # weight(snr (B,)) -> per-example weights (min-SNR and the like); per-example loss = mean over trailing axes
ddpm_step(model, schedule, x, k, generator, cond=None, target="eps", clip_x0=None, variance="beta"|"posterior")
ddpm_sample(model, schedule, shape, generator, cond=None, target="eps", clip_x0=None, x_T=None,
            return_path=False, variance="beta")          # no noise drawn at k = 1; path = [x_T, ..., x_0]
ddim_grid(T, steps, k_start=None) -> [k_start, ..., 1]   # round(linspace), strictly decreasing
ddim_step(model, schedule, x, k, k_prev, generator, cond=None, target="eps", eta=0.0, clip_x0=None)
    # eps re-derived from the clipped x0 when clipping; noise drawn only when sigma > 0
ddim_sample(model, schedule, shape, generator, steps=50, eta=0.0, cond=None, target="eps", clip_x0=None,
            x_T=None, k_start=None, return_path=False)   # eta=1, steps=T == ddpm_sample(variance="posterior")
ddim_invert(model, schedule, x0, steps=50, cond=None, target="eps"|"v", k_end=None, return_path=False)
    # the noise is read at the current point (one step late): the round-trip error shrinks with steps
guided(model, scale, null_cond=None)                    # callable: u + scale (c - u); .null_cond(n) passes through
prior_kl(schedule, x0) -> (B,) float64 nats              # KL(q(x_T | x0) || N(0, I))
```

## FROZEN 2026-11-14 22:45: lab/flowmatch.py

sha256 499839db8afd18afabf6de8927ef79fd97777d6614302f7ed9e22e9085e35758

```python
METHODS = {"euler": 1, "midpoint": 2, "heun": 2, "rk4": 4}   # model calls per step
linear_path(x0, noise, t) -> (x_t, v)                    # x_t = (1 - t) x0 + t noise, v = noise - x0
sample_t(n, generator, t_dist="uniform"|"logit_normal", mean=0.0, std=1.0)
fm_loss(model, x0, generator, cond=None, t_dist="uniform", p_uncond=0.0, null_cond=None, t=None, noise=None,
        reduction="mean"|"none")                         # draws: t, noise, dropout mask
ode_step(velocity, x, t, t_next, method="euler", cond=None)   # either direction
ode_sample(velocity, shape, generator, steps=50, method="euler", cond=None, x_init=None, time_grid=None,
           return_path=False)                            # grid linspace(1, 0, steps+1); a 0 -> 1 grid maps data
                                                         # to noise
reflow_pairs(velocity, shape, generator, steps=100, method="euler", cond=None) -> (noise, x)
straightness(velocity, x_init, steps=100, cond=None) -> (B,)  # mean over Euler steps of mean((x_init - x_end - v)^2)
ot_couple(x0, noise) -> noise reordered                  # exact minibatch OT (scipy Hungarian), squared distance
```

## FROZEN 2026-11-14 22:45: lab/gentrain.py

sha256 00501c0f0dbca6a761d018d9ab691d8ed4f03ebe92e2922a4da04e613ad4bfb3

```python
EMA(model, decay=0.999)  .update(model)  .model (eval, no grad)  .state_dict()  .load_state_dict(s)
    # parameters averaged, buffers copied
diffusion_objective(schedule, **diffusion_loss_kwargs) -> loss_fn
flow_objective(**fm_loss_kwargs) -> loss_fn              # loss_fn(model, x, cond, generator) -> scalar
batches(data, batch, generator) -> (x, cond)             # data: tensor | (x, cond) | fn(n, generator)
train_steps(model, loss_fn, data, steps, batch=128, lr=2e-4, seed=0, ema_decay=None, clip=1.0, warmup=0,
            weight_decay=0.0, log=None, log_every=100) -> {"losses": [float], "ema": EMA | None}
    # AdamW; one generator seeded by seed draws batches (with replacement) and everything the loss draws;
    # linear warmup; grad-norm clip (None: off); model left in eval mode
```

## FROZEN 2026-11-14 22:45: lab/vae.py

sha256 e9a88005cfe5b52733eafd561eb3aca7a44c30c55ea18a3fa30e1ed2d49c84a0

```python
reparameterise(mean, logvar, generator);  gaussian_kl(mean, logvar)   # elementwise KL to N(0, 1)
MLPVAE(dim, latent, width=256, depth=2, likelihood="bernoulli"|"gaussian", shape=None, seed=0)
ConvVAE(in_channels=1, latent_channels=4, width=32, halvings=2, likelihood="gaussian", seed=0)
    # latents (B, latent_channels, H / 2**halvings, W / 2**halvings); resize-conv decoder; ValueError on a size
    # that is not a multiple of 2**halvings
  both: .encode(x) -> (mean, logvar)  .decode(z) -> logits | mean  .nll(x, out) -> (B,) nats
        .mean(out)  .forward(x, generator) -> (out, mean, logvar, z)  .reconstruct(x)
        .generate(n, generator, size=None)  .latent_shape(size=None)
        # "gaussian": one learned scalar obs_logvar
elbo_terms(model, x, generator, beta=1.0, free_bits=0.0) -> {"rec", "kl", "loss", "elbo"}   # batch means;
    # free_bits floors each latent number's batch-mean KL in the loss only
train_vae(model, data, steps, batch=128, lr=1e-3, seed=0, beta=1.0, free_bits=0.0, beta_warmup=0, log=None,
          log_every=100) -> {"rec": [...], "kl": [...]}  # Adam; beta rises linearly over beta_warmup steps
latent_scale(model, x) -> 1 / std of the posterior means
iw_log_likelihood(model, x, generator, k=64) -> (B,)     # duck-typed: needs encode, decode, nll
```

Example (Book 13 or 14 calling the first group):
```python
import torch
from lab.denoisers import UNet
from lab.diffusion import cosine_schedule, ddim_sample
from lab.flowmatch import ode_sample
from lab.gentrain import diffusion_objective, flow_objective, train_steps

x = torch.randn(512, 2, 64)                              # mels (B, C, L)
net = UNet(2, base=32, dims=1, cond_dim=16, seed=0)
cond = torch.randn(512, 16)
s = cosine_schedule(1000)
train_steps(net, diffusion_objective(s, target="v", p_uncond=0.1), (x, cond), steps=200, batch=32)
g = torch.Generator().manual_seed(1)
out = ddim_sample(net, s, (4, 2, 64), g, steps=50, cond=cond[:4], target="v")
flow = UNet(2, base=32, dims=1, seed=0)
train_steps(flow, flow_objective(t_dist="logit_normal"), x, steps=200, batch=32)
out = ode_sample(flow, (4, 2, 64), g, steps=20, method="heun")
```

## Second group

Tests: `code/lab/tests/test_toy2d.py`, `test_genmetrics.py`, `test_scenes.py`: 47 tests, about 15 s at one thread.
- toy2d: the score against autograd, the density integrating to 1, the diffusion and flow oracles driving lab.diffusion
  and lab.flowmatch to every mode, the mode weights kept, a mutant oracle (no signal scaling) caught.
- genmetrics: Frechet distances of known Gaussians (and against scipy's sqrtm for non-commuting covariances), a mutant
  without the factor 2, unbiased estimators near 0 on equal laws, the sliced distance of a known shift.
- scenes: the grader passes 4,499 of 4,500 clean scenes (seeds 2-4; 1,500 each); mutant images (colours swapped,
  mirrored, blank) fail the claims they break. **The grader's own accuracy falls on degraded images** (500 scenes,
  seed 5): Gaussian noise of std 0.03 1.000 all-claims, 0.06 0.970, 0.10 0.696 (speckles become blobs); a 3x3 box
  blur 0.796 (small shapes lose their corners). Chapters that grade samples print the grader's accuracy on their own
  reference images beside the samples' scores.

## FROZEN 2026-11-14 22:55: lab/toy2d.py

sha256 6ffcdf63435fa31b0f14160d3b3014742ba181f8a2698ed4eb6a2b2b236a9113

```python
NAMES = ("gaussian", "two_modes", "ring8", "grid25", "moons", "spiral")   # all isotropic Gaussian mixtures
Mixture(weights (K,), means (K, D), stds (K,))           # frozen dataclass, float64
    .K  .scaled(a, s) (law of a X + s Z)  .convolved(sigma)  .log_density(x)  .responsibilities(x) -> (B, K)
    .score(x) -> (B, D)  .sample(n, generator)  .sample_labelled(n, generator) -> (x, component ids)
    # results in the input's dtype; samples float32; sample draws component ids, then the noise
mixture(name) -> Mixture;  sample(name, n, generator)
    # gaussian N((1, -0.5), 0.5^2); two_modes 0.8/0.2 at x = -1.5 / +1.5, std 0.3; ring8 radius 2, std 0.1;
    # grid25 5x5 on [-2, 2], std 0.05; moons 2 x 24 components, std 0.08; spiral 48 components, std 0.07
diffusion_oracle(mix, schedule, target="eps") -> model(x, t, cond=None)   # exact E[target | x_k], k = round(tT)
velocity_oracle(mix) -> velocity(x, t, cond=None)        # exact E[noise - x0 | x_t]; one call per distinct t
modes_covered(samples, mix, radius=3.0, min_share=0.25) -> {"modes", "of", "quality", "counts"}
    # quality: share within radius * std of the nearest mean; a mode is covered with >= min_share of its
    # expected high-quality count
density_grid(mix, lim=3.0, n=200) -> (xs, ys, density (n, n))   # rows indexed by y
```

## FROZEN 2026-11-14 22:55: lab/genmetrics.py

sha256 e1cba6ba42fa87ed42d6f3474974d985df52250ab0de101b670c1f27d1f9ab10

```python
# features (n, d) (flattened if more axes), float64 inside, Python floats out
gaussian_stats(feats) -> (mean, cov)                      # n - 1 denominator
frechet_distance(mu1, cov1, mu2, cov2) -> float           # trace term via eigvalsh(C1^(1/2) C2 C1^(1/2))
fid_from_features(real, fake) -> float                    # biased upwards at small n: compare at equal n
kid(real, fake, generator, subsets=10, size=1000) -> (mean, std)   # unbiased MMD^2, kernel (a.b/d + 1)^3
precision_recall(real, fake, k=3) -> (precision, recall)  # k-NN manifolds
density_coverage(real, fake, k=5) -> (density, coverage)
sliced_wasserstein(a, b, generator, projections=256) -> float   # SW2; unequal sizes compared at quantiles
mmd_rbf(a, b, bandwidths=(0.1, 0.5, 1.0, 2.0)) -> float   # unbiased MMD^2, sum of Gaussian kernels
nearest_distance(samples, train) -> (dist (n,), idx (n,)) # tensors
bits_per_dim(nll_nats, dims, bin_width=None) -> float     # bin_width 2/256 for 8-bit data in [-1, 1]
classifier_score(probs (n, classes)) -> float             # exp E KL(p(y|x) || p(y)), our classifier
```

## FROZEN 2026-11-14 22:55: lab/scenes.py

sha256 cd6a18ed6c9430712b8cd0e4dfd4379a3f18505e26d1fcddbd5deefa44f0c749

```python
COLOURS = {"red", "green", "blue", "yellow", "purple", "cyan": (r, g, b)}   BACKGROUND = (0.10, 0.10, 0.12)
SHAPES (from lab.images: square, disc, triangle, cross)   SIZES = ("small", "large")
POSITIONS = 3x3 cells row by row ("top left", "top", ..., "centre", ..., "bottom right")
RELATIONS = ("left of", "right of", "above", "below")
VOCAB = 24 words, id 0 "<pad>"
Obj(shape, colour, size, centre (row, col) px, radius px)  .box -> (r0, c0, r1, c1)     # frozen dataclass
Scenes(images (n, 3, size, size) float32 [0, 1], captions [str], objects [[Obj]])
make_scenes(n, seed, size=32, objects=(1, 2), exclude=(), only=None) -> Scenes
    # numpy default_rng(seed); 1 or 2 objects, never overlapping (1.5 px gap), never ambiguous (a single centre
    # is off the cell borders; two centres differ clearly more on one axis); exclude / only: (colour, shape) pairs
make_scene(rng, size=32, objects=(1, 2), exclude=(), only=None) -> [Obj]
radius_range(size_word, size=32)            # small 3-4.5 px, large 6-8 px at 32
shape_mask(shape, centre, radius, size, supersample=4) -> (size, size) coverage
render(objects, size=32) -> (3, size, size);  cell(centre, size=32);  relation(a, b);  caption_of(objects, size=32)
    # "a large red disc at the top left" | "a small blue square left of a large yellow cross"
layout_map(objects, size=32) -> (size, size) long (0 background, 1 + SHAPES index)
outline_map(objects, size=32) -> (1, size, size) float edges
encode_captions(captions, length=None) -> (ids (n, L), mask (n, L));  decode_ids(ids) -> [str]
parse_caption(caption) -> {"objects": [{"size", "colour", "shape"}], "where", "relation"}   # ValueError off-grammar
find_objects(image, min_pixels=4, threshold=0.25) -> [Obj], largest first     # no learned part
check_caption(image, caption) -> {"count", "colour", "shape", "size", "place", "all": bool, "found": [Obj]}
    # two identical objects in a caption may be matched either way round
grade(images, captions) -> {claim: share}   # about 12 ms an image
```

## FROZEN 2026-11-15 (with ch. 6): lab/genzoo.py

sha256 73acc34fce2d374f7dfa44f8b09770898753dcba7fd253016bde2f89ee5d2dcb

```python
SmallCNN(in_channels=1, classes=10, width=16, size=28, seed=0)   # two conv blocks, 128 features, linear head
    .features(x, depth=3)  # 1, 2: conv blocks averaged over positions (width, 2 width); 3: the 128 before the head
    .embed(x, depth=3, batch=500)  .probs(x, batch=500)          # no-grad, batched
train_classifier(model, x, y, steps, batch=64, lr=1e-3, seed=0);  accuracy(model, x, y)
scene_labels(scenes) -> colour index * 4 + shape index of the first object (24 classes)
fashion_classifier(**changes)   # cached, frozen, .report["test_accuracy"] = 0.8958 at the defaults (3,000 steps)
scenes_classifier(**changes)    # cached on make_scenes(20000, 11); not trained yet (ch. 26 is the first user)
fashion_vae(beta=1.0, **changes)  # ConvVAE(1, 4, width 16, 2 halvings, "bernoulli"), 1,500 steps of 64, cached,
                                  # frozen; .report: step, rec, kl per 100 steps. About 2 min per beta at one thread.
is_cached(kind, **changes)
```
The cache key is the file's bytes plus the settings: editing genzoo.py retrains every model that later chapters load
(ch. 6 trained the classifier and beta 0.25, 0.5, 1, 2, 4). Tests: code/lab/tests/test_genzoo.py, 6 tests, about 8 s.

## FROZEN 2026-11-15 (with ch. 17): lab/maskdiff.py

sha256 5efde27ead3ebd580dd8426e7a91de8e8c144c5e573d75baede501c0fe1a543e

```python
mask_forward(x, t, mask_id, generator) -> (z, masked)   # x (B, L) long, t (B,) in [0, 1]: each token masked w.p. t
maskdiff_loss(model, x, mask_id, generator, weighted=True, t=None, eps=1e-3)
    # weighted=True: the masked-diffusion bound in nats per token, (1/t) * summed masked cross-entropy / L,
    # one uniform time per row (t clamped to [eps, 1]); weighted=False: mean cross-entropy per masked token
    # (mask-predict). The mask id is never a valid output. model(z) -> logits (B, L, V), as lab.gpt.GPT.
maskdiff_sample(model, shape, mask_id, steps, generator) -> (B, L) long
    # from all-masked at t = 1, `steps` equal steps; from t to s each masked token is revealed w.p. (t - s) / t
```
Tests: code/lab/tests/test_maskdiff.py, 5 tests with an exact two-token denoiser (bound tight at log 2 / L), about 2 s.
Ch. 17 makes its bidirectional transformer from lab.gpt.GPT by zeroing each block's `attention.future` buffer.
