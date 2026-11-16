"""Phase A briefs of One Artificial Intelligence Book 12, Generative Models I: Foundations and Images. Read by
tools/make_briefs.py.

What a step prints decides what the chapter says: every expected result below is a plan, and every number in a hook is a
guess until a step prints it. Facts are leads until a ledger row says otherwise; no arXiv id below has been checked yet.

One question runs through the book: what does a generative model learn, and how would you know? Part I learns a density
and pays for it (pixel by pixel, a bound, a codebook, an invertible map). Part II gives up the density (a game, an
energy, a score). Part III turns noise into data along a path (diffusion, its SDE and ODE, flow matching, straighter
paths, discrete data). Part IV builds the image systems on top (latents, backbones, text, control, editing, measuring,
scale).

Running examples, small enough for one laptop thread:
  POINTS   lab.toy2d: eight Gaussians on a ring, a 5x5 grid, two moons, a spiral, a checkerboard. The Gaussian
           mixtures have exact densities and exact noisy scores, so every 2D chapter can compare a learned quantity with
           the truth. Every method of the book is shown here first, where one can see each step.
  DIGITS   scikit-learn's bundled 8x8 digits, 17 grey levels: a discrete image set that trains in seconds (Part I's
           likelihood models, ch. 9's energy model, ch. 17's discrete diffusion on pixels).
  FASHION  Fashion-MNIST 28x28 (approved 2026-11-05): Part I's VAE project, Part II's image GANs, Part III's project,
           Part IV's latents. Long runs are cached by lab.runcache and say so in print. Fast tests never import it.
  SCENES   lab.scenes: coloured shapes on a canvas with a caption, a layout and boxes ("a red disc above a blue square"):
           Part IV's text conditioning, control, editing and project. Generated, so every caption is exactly true and
           a program can check whether a sample obeys its caption.
  TEXT     our own corpus (lab.corpus): ch. 17's discrete diffusion of text, beside Book 5 ch. 23's mask-predict.

Measuring devices, all programs: exact log-likelihoods where a model has one; on points, the sliced Wasserstein distance
and the analytic density of the truth; on images, a Frechet distance and precision and recall on the features of a
classifier we train ourselves (lab.genzoo), never Inception weights (no pretrained weights: run-file rule). Chapter 24
defines FID and audits it; chapters 14-23 use it with a forward pointer and say which features it reads. Any "human"
judgement is a seeded STAND-IN program and print says so.

Evidence tiers, named in every chapter: MEASURED HERE (our models, our data), MECHANISM ON A STAND-IN (a planted effect
on a toy whose size we chose), NOT REPRODUCED (published systems and numbers, in dated boxes or paper files).

Lab (proposed at Phase A, frozen in the lab stint before chapter 1, because Books 13 and 14 call them): lab/toy2d.py,
lab/diffusion.py, lab/flowmatch.py, lab/denoisers.py, lab/gentrain.py, lab/vae.py, lab/genmetrics.py, lab/scenes.py. Later,
with the chapter that needs it: lab/genzoo.py (cached classifiers and VAEs, ch. 6/19/24), lab/maskdiff.py (ch. 17).
Chapters build each mechanism in their own steps first, then show that the lab module computes the same thing.

Ports: 35000-35999, used only by ch. 25's data-parallel steps (steps of chapter N: 35000 + 10 N to + 9; tests: 35500 +
10 N to + 9).
"""

SLUG = "generative-images"
PFX = "gi"
HEAD = "One Artificial Intelligence Book 12 --- Generative Models I: Foundations and Images"

TOY = "lab.toy2d: generated 2D distributions with exact densities and noisy scores (seeded); no download"
DIGITS = "scikit-learn's bundled 8x8 digits (lab.images.load_digits), 17 grey levels; no download"
FASHION = ("Fashion-MNIST (approved 2026-11-05, lab.images.load_fashion, .data-cache); long runs cached; fast tests use "
           "lab.images.make_shapes instead")
SCENES = "lab.scenes: generated coloured shapes with captions, layouts and boxes (seeded); no download"
CORPUS = "our own text (lab.corpus, Book 5's One Course corpus)"


def ch(num, slug, title, kind, pages, hook, sections, defines, uses, arc, failures, problem, facts,
       papers=(), figures=(), lab=(), data=TOY):
    return dict(slug=f"{num:02d}-{slug}", title=title, kind=f"{kind}, {pages} pp", hook=hook, sections=list(sections),
                defines=list(defines), uses=list(uses), arc=list(arc), failures=list(failures), problem=problem,
                facts=list(facts), papers=list(papers), figures=list(figures), lab=list(lab), data=data)


PART_LIKELIHOOD = [
    ch(1, "what-generative-modelling-is", "What Generative Modelling Is", "lesson", 15,
       "Two models of the same 2,000 points. One draws samples you cannot tell from the data; on 2,000 fresh points it "
       "scores a log-likelihood far below a single wide Gaussian's, because every sample it draws is a training point "
       "with a little noise. The other scores well and draws a blur between the modes. Which one learned the "
       "distribution? Neither number alone says.",
       ["Learning a distribution", "Densities you can count: histograms and kernels", "Sampling from a model",
        "Held-out likelihood and what it rewards", "Copies, modes and blur", "The map of methods"],
       ["generative model", "density estimation", "kernel density estimate", "bandwidth (of a kernel)",
        "likelihood-based model", "implicit generative model", "mode coverage", "copy check"],
       ["probability density function, uniform and categorical distributions (B1 ch. 17)",
        "Gaussian distribution, multivariate Gaussian (B1 ch. 18)", "maximum likelihood estimate, log-likelihood (B1 ch. 21)",
        "curse of dimensionality (B2 ch. 11)", "Gaussian mixture, expectation-maximisation (B2 ch. 21)",
        "generative classifier (B2 ch. 23; generative model stays here, by the sync of 2026-11-05)",
        "memorisation (B3 ch. 27)", "k-nearest neighbours (B2 ch. 11)", "test set (B2 ch. 5)"],
       ["s01_points: draw 2,000 training and 2,000 test points from the eight-Gaussian ring (lab.toy2d), print shapes, means",
        "s02_histogram: a 2D histogram as a density: bins, normalisation, held-out log-likelihood, -inf on an empty bin",
        "s03_kernels: a Gaussian kernel density estimate written by hand; check it integrates to 1 on a grid",
        "s04_bandwidth: sweep the bandwidth: train log-likelihood rises without limit, test log-likelihood peaks",
        "s05_sample_kde: sampling from a KDE is pick a training point, add kernel noise: ten lines",
        "s06_copies: the tiny bandwidth's samples sit on training points: the copy check (nearest training distance against "
        "the test set's own nearest distances)",
        "s07_gmm: a Gaussian mixture by EM (scikit-learn, B2 ch. 21 recalled): log-likelihood, samples, components",
        "s08_too_few: the same mixture with 4 components: decent likelihood, half the modes merged into blur",
        "s09_coverage: mode coverage and high-quality share of samples, from the ring's known modes",
        "s10_disagree: rank five models by test log-likelihood and by coverage: the two rankings disagree",
        "s11_digits: the same KDE on 64-dimensional digits: the best bandwidth's samples are noisy copies (curse of "
        "dimensionality made visible)",
        "s12_map: a table of the book's families: exact likelihood? one-pass sampling? latent? (printed from a dict the "
        "later chapters fill in)"],
       ["wrong: a KDE with a tiny bandwidth: samples indistinguishable from data, held-out likelihood terrible: it copies",
        "crashes or wrong: a histogram with an empty bin gives a test log-likelihood of -inf (one point kills the average)",
        "wrong: a mixture with too few components: good average likelihood, modes merged (coverage shows it)"],
       "Choosing a bandwidth honestly: from training and held-out likelihoods, copy distances and mode coverage of a "
       "family of KDEs, to the named result, the bandwidth window inside which a KDE neither copies nor blurs, and why it "
       "closes as the dimension grows. Interview angles: what a generative model gives you; likelihood vs sample quality "
       "(Theis et al.); how to tell a copying model from a good one.",
       ["Theis, van den Oord and Bethge, 2016, A note on the evaluation of generative models (arXiv:1511.01844): "
        "likelihood and sample quality can be largely independent",
        "Silverman 1986 bandwidth rule (book; cite only if quoted, else derive the rule from the run)",
        "dated: the families behind well-known public image generators, from their own reports; not reproduced"],
       figures=["chart: the ring's training points and samples of three KDEs (tiny, good, wide bandwidth)",
                "chart: train and test log-likelihood against bandwidth (log x), with the peak marked",
                "chart: nearest-training-distance histograms: test points against tiny-bandwidth samples",
                "schematic: the map of methods (likelihood, latent, adversarial, energy/score, path) with chapters"],
       lab=["lab/toy2d.py (stint): sample, log_density, modes_covered", "lab/genmetrics.py (stint): nearest_distance"]),

    ch(2, "autoregressive-image-models", "Autoregressive Image Models", "lesson", 15,
       "A small convolutional network models 8x8 digits pixel by pixel and reports a loss of almost nothing per pixel. "
       "Its samples are noise. One mask, centred one pixel too far, lets each pixel read itself. The fixed model costs "
       "about two bits a pixel, trains in seconds, and needs 64 network calls to draw one digit where training needed one.",
       ["An image as a sequence", "Masked convolutions", "Mask types A and B", "Bits per dimension",
        "The blind spot", "Sampling cost", "Conditioning on a class"],
       ["raster order", "masked convolution", "blind spot (of a masked convolution)", "bits per dimension", "exposure bias"],
       ["autoregressive model (B5 ch. 23)", "causal mask, leak (B5 ch. 7)", "convolution, receptive field, padding (B3 ch. 16)",
        "softmax, cross-entropy, bit, nat (B1 ch. 23; B2 ch. 7)", "residual block (B3 ch. 17)",
        "gated linear unit (B5 ch. 14)", "teacher forcing (B3 ch. 19)", "test of causality before training (B5 ch. 7, "
        "lab.checks.assert_causal, extended here to images)"],
       ["s01_sequence: 8x8 digits as 64 values in 17 levels; the chain rule written for raster order",
        "s02_count: the best fully factorised model (one categorical per pixel): bits per dimension, its samples",
        "s03_mask: a masked 3x3 convolution: mask A excludes the centre, mask B includes it; print the masks",
        "s04_network: a stack of one mask-A then masked-B layers with a 17-way softmax per pixel",
        "s05_train: train in seconds; bits per dimension on held-out digits against s02",
        "s06_centre: mask B in the first layer: loss near zero, samples noise (the leak)",
        "s07_test: a gradient test of raster causality, before training: catches s06",
        "s08_blind_spot: the same test reports which earlier pixels each output cannot see: the blind spot, drawn",
        "s09_gated: vertical and horizontal stacks (gated PixelCNN): the blind spot gone, bits per dimension again",
        "s10_sample: sample pixel by pixel: 64 forward passes, timed against one training pass",
        "s11_class: condition on the digit class (one embedding added per layer): class-conditional samples",
        "s12_fashion: the same model on Fashion-MNIST quantised to 8 levels at 28x28: bits per dimension and the price of "
        "784 sequential passes (cached)"],
       ["wrong: mask B in the first layer: each pixel predicts itself; excellent loss, noise samples",
        "wrong: the blind spot: stacked masked convolutions never see a wedge of earlier pixels (measured by the gradient test)",
        "crashes: sampling a class-conditional model with an unconditional batch shape (or similar: what the step prints decides)"],
       "The price of exactness: from bits per dimension, sample cost in network calls and the blind spot's size, to the "
       "named result, the number of sequential calls and the bits a digit costs, and how both scale with resolution. "
       "Interview angles: mask A vs B; why bits per dimension; why sampling is slow and training is not; the blind spot.",
       ["van den Oord, Kalchbrenner and Kavukcuoglu, 2016, Pixel Recurrent Neural Networks (arXiv:1601.06759): PixelCNN, "
        "masks A and B, reported bits per dimension",
        "van den Oord et al., 2016, Conditional Image Generation with PixelCNN Decoders (arXiv:1606.05328): gated layers, "
        "the blind spot, vertical and horizontal stacks",
        "Salimans et al., 2017, PixelCNN++ (arXiv:1701.05517): discretised logistic mixture, in prose"],
       papers=["van den Oord, Kalchbrenner and Kavukcuoglu, 2016, Pixel Recurrent Neural Networks",
               "van den Oord et al., 2016, Conditional Image Generation with PixelCNN Decoders"],
       figures=["schematic: masks A and B on a 3x3 kernel, and raster order over an 8x8 grid",
                "chart: which earlier pixels a centre output sees, plain stack against gated stacks (heat map)",
                "image grid: samples of the factorised model, the leaky model and the fixed one",
                "chart: bits per dimension during training, leaky against fixed"],
       data=DIGITS + "; " + FASHION),

    ch(3, "variational-autoencoders", "Variational Autoencoders", "lesson", 18,
       "Chapter 23 of Book 3 decoded random codes and got nothing like clothes. Add one term to the loss, a KL divergence "
       "that pulls each code towards a standard Gaussian, and random codes decode to plausible items. Give the decoder "
       "enough power and the same model learns to ignore its codes entirely: the bound improves, and every latent unit "
       "goes silent.",
       ["From autoencoder to generator", "The ELBO, recalled", "Encoders that output distributions",
        "Reparameterisation in practice", "What the two terms trade", "Posterior collapse", "Free bits and annealing",
        "Estimating the likelihood"],
       ["variational autoencoder", "amortised inference", "amortisation gap", "posterior collapse", "active latent unit",
        "KL annealing", "free bits", "beta-VAE", "importance-weighted estimate"],
       ["evidence, evidence lower bound, latent variable (B2 ch. 21)", "variational inference, mean-field (B2 ch. 25)",
        "reparameterisation trick (B4 ch. 12; sync ruling: Book 12 recalls)", "KL divergence, Jensen's inequality (B1 ch. 24)",
        "importance sampling, importance weight (B1 ch. 20)", "autoencoder, latent code, reconstruction loss, bottleneck "
        "(B3 ch. 23)", "prior, posterior (B1 ch. 19)", "multivariate Gaussian (B1 ch. 18)", "masked convolution (ch. 2)"],
       ["s01_ae_recall: Book 3's autoencoder on digits; decode 16 random codes: not digits",
        "s02_encoder_dist: the encoder outputs a mean and a log-variance; the KL to N(0, I) in closed form, checked by "
        "Monte Carlo",
        "s03_elbo: reconstruction (Bernoulli or Gaussian log-likelihood) plus KL: the loss, in nats per image",
        "s04_reparam: sample z = mean + sigma * eps; gradients flow; the score-function estimator's variance beside it "
        "(why reparameterise, measured)",
        "s05_train: train an MLP VAE on Fashion-MNIST: rate and distortion over epochs",
        "s06_sample: decode prior samples: items now; blurrier than reconstructions",
        "s07_beta: beta from 0.1 to 4: KL against reconstruction, and sample quality by eye and by our classifier's "
        "confidence",
        "s08_active: count active latent units (variance of the encoder mean over data > 0.01) at each beta",
        "s09_collapse: give the decoder a PixelCNN head (ch. 2): the bound improves, KL falls to zero, codes ignored",
        "s10_free_bits: free bits and KL annealing on the same model: KL held up, codes used again",
        "s11_iw: the importance-weighted estimate of log p(x) with k = 1, 10, 100: the gap to the ELBO",
        "s12_gap: refine one image's encoder output by gradient steps: the amortisation gap, measured"],
       ["wrong: posterior collapse with a strong decoder: a better ELBO and a latent that carries nothing",
        "nolearn: a Gaussian decoder with fixed variance on the wrong scale: KL dominates or vanishes (what prints decides)",
        "wrong: reporting the ELBO as the log-likelihood: the importance-weighted estimate shows how much is missing"],
       "What the bits pay for: from rate, distortion, active units and the importance-weighted gap of a family of beta "
       "values, to the named result, the share of the bound spent on the code and the beta at which collapse begins. "
       "Interview angles: derive the ELBO; why reparameterise; posterior collapse and two cures; why VAE samples blur.",
       ["Kingma and Welling, 2013, Auto-Encoding Variational Bayes (arXiv:1312.6114)",
        "Rezende, Mohamed and Wierstra, 2014, Stochastic backpropagation (arXiv:1401.4082): same idea, in prose",
        "Bowman et al., 2015, Generating sentences from a continuous space (arXiv:1511.06349): KL annealing, collapse",
        "Kingma et al., 2016, Improved variational inference with inverse autoregressive flow (arXiv:1606.04934): free bits",
        "Higgins et al., 2017, beta-VAE (ICLR; check an open copy) for the term",
        "Burda, Grosse and Salakhutdinov, 2015, Importance weighted autoencoders (arXiv:1509.00519)",
        "Cremer, Li and Duvenaud, 2018, Inference suboptimality in VAEs (arXiv:1801.03558): amortisation gap"],
       papers=["Kingma and Welling, 2013, Auto-Encoding Variational Bayes"],
       figures=["schematic: encoder to mean and variance, the reparameterised draw, decoder, and the two terms of the loss",
                "chart: rate against distortion for the beta sweep (the curve the project reuses)",
                "image grid: reconstructions and prior samples at three betas",
                "chart: KL per latent unit, collapsed against free bits"],
       lab=["lab/vae.py (stint): MLPVAE, elbo_terms, iw_log_likelihood; the chapter builds them first in its steps"],
       data=DIGITS + "; " + FASHION),

    ch(4, "vq-vae", "VQ-VAE", "lesson", 15,
       "A codebook of 512 vectors, and after training the model uses nine of them. The reconstructions are fine, so the "
       "loss looks fine. Reset the dead codes from encoder outputs and the same model uses most of its codebook, "
       "rebuilds better, and its codes become something a second model can learn to write.",
       ["Discrete codes", "Nearest-codebook quantisation", "Gradients through a choice", "The three losses",
        "Codebook collapse", "Keeping codes alive", "A prior over codes"],
       ["vector quantisation", "codebook", "commitment loss", "straight-through estimator", "codebook collapse",
        "dead code", "codebook usage"],
       ["variational autoencoder (ch. 3)", "k-means (B2 ch. 19)", "exponential moving average (B3 ch. 11)",
        "perplexity (B5 ch. 1; codebook usage is reported as the perplexity of code counts)",
        "masked convolution (ch. 2)", "entropy (B1 ch. 23)", "detach, stop-gradient (B3 ch. 5, ch. 25)",
        "quantisation (B10 ch. 3: a different sense, about number formats; curate the links)"],
       ["s01_quantise: nearest-codebook lookup on 2D points with 8 codes: a Voronoi partition",
        "s02_no_grad: the encoder gets no gradient through argmin: training stalls (printed grad norm 0)",
        "s03_straight_through: copy the decoder's gradient to the encoder output: z + (q - z).detach()",
        "s04_losses: reconstruction, codebook and commitment terms; beta's role",
        "s05_train: a conv VQ-VAE on Fashion-MNIST with 512 codes on a 7x7 grid: error and codes used",
        "s06_collapse: count usage: a handful of codes carry everything",
        "s07_kmeans_init: initialise the codebook by k-means on early encoder outputs",
        "s08_ema: EMA codebook updates in place of the codebook loss",
        "s09_reset: replace dead codes by random encoder outputs every N steps: usage and error",
        "s10_compare: the four variants: error, usage, codebook perplexity, seconds",
        "s11_prior: a small PixelCNN (ch. 2) over the 7x7 code grid; sample codes, decode: new items",
        "s12_bits: bits per image: 49 codes of 9 bits against 784 pixels of 8"],
       ["nolearn: no gradient reaches the encoder through the argmin",
        "wrong: codebook collapse: low reconstruction error, nine codes in use",
        "wrong (or nolearn): a commitment weight too large freezes the encoder on the first codes (what prints decides)"],
       "A codebook budget: from usage, error and bits per image across codebook sizes and fixes, to the named result, "
       "the effective codebook size each fix buys and the bits a 28x28 item costs as 49 codes. Interview angles: the "
       "straight-through estimator and what it gets wrong; why codebooks collapse; why a second-stage prior is needed.",
       ["van den Oord, Vinyals and Kavukcuoglu, 2017, Neural Discrete Representation Learning (arXiv:1711.00937)",
        "Razavi, van den Oord and Vinyals, 2019, VQ-VAE-2 (arXiv:1906.00446): hierarchy, in prose",
        "Bengio, Leonard and Courville, 2013, straight-through estimator (arXiv:1308.3432)",
        "Esser, Rombach and Ommer, 2020, VQGAN (arXiv:2012.09841): perceptual and adversarial losses, in prose",
        "Mentzer et al., 2023, Finite scalar quantization (arXiv:2309.15505): a codebook-free alternative, in prose",
        "dated: image tokenisers in public systems, from their reports; not reproduced"],
       papers=["van den Oord, Vinyals and Kavukcuoglu, 2017, Neural Discrete Representation Learning"],
       figures=["chart: 2D points, the codebook and its Voronoi cells before and after training",
                "chart: code usage histograms, collapsed against reset (log y)",
                "image grid: reconstructions of the four variants and prior samples"],
       lab=["none: the chapter's VQ-VAE stays in its steps (residual quantisation belongs to Book 13's audio codecs)"],
       data=FASHION + "; " + TOY),

    ch(5, "normalising-flows", "Normalising Flows", "lesson", 16,
       "A flow maps a Gaussian to the two moons and reports an exact log-likelihood, to the last digit. Ask it for the "
       "eight separated Gaussians and it draws thin bridges between them that the data never had: an invertible "
       "continuous map cannot tear one blob into eight, so it stretches. Exact and limited, both measured.",
       ["Change of variables", "Invertible layers with cheap determinants", "Coupling layers", "Training by exact "
        "likelihood", "Dequantisation", "Flows on images", "What a flow cannot do"],
       ["normalising flow", "base distribution", "change-of-variables formula", "coupling layer", "affine coupling layer",
        "dequantisation"],
       ["determinant (B1 ch. 3)", "Jacobian (B1 ch. 13)", "log-likelihood (B1 ch. 21)", "bits per dimension (ch. 2)",
        "multivariate Gaussian (B1 ch. 18)", "lab.gradcheck (B1 ch. 15) for the log-determinant check"],
       ["s01_1d: change of variables in one dimension: push a Gaussian through tanh and a cubic; histogram against formula",
        "s02_2d_jacobian: a 2D linear map: density times 1/|det|; check by sampling",
        "s03_planar_cost: a general 2D network's log-determinant by autograd: exact, and cubic in the dimension (timed)",
        "s04_coupling: an affine coupling layer: half the coordinates scale and shift the other half; triangular Jacobian",
        "s05_invert: inverse(forward(x)) == x, and the log-determinant against autograd (a test before training)",
        "s06_stack: stack couplings with alternating halves; train on two moons by exact likelihood",
        "s07_broken_det: drop the log-determinant from the loss: the flow shrinks everything to the mode (nolearn or wrong)",
        "s08_ring: train on the eight Gaussians: likelihood good, samples bridged; the density drawn",
        "s09_dequant: digits as integers: likelihood without dequantisation diverges; uniform dequantisation fixes it",
        "s10_images: a RealNVP-style flow on 8x8 digits: bits per dimension against ch. 2's PixelCNN",
        "s11_sample_cost: one pass to sample, one to score: timed against ch. 2",
        "s12_limits: parameters per dimension, and the topology argument checked on the ring"],
       ["wrong: no log-determinant in the loss: the likelihood \"improves\" while the density collapses",
        "crashes: an affine scale that reaches zero or explodes (log-scale unbounded): inf or nan in the determinant",
        "wrong: continuous likelihood on discrete pixels: the log-likelihood grows without bound"],
       "The cost of an exact density: from bits per dimension, parameters, sample and scoring passes on digits and the "
       "bridge mass on the ring, to the named result, a side-by-side ledger of what a flow and a PixelCNN pay for the "
       "same likelihood. Interview angles: the change-of-variables formula; why coupling layers; dequantisation; what a "
       "flow cannot represent.",
       ["Dinh, Sohl-Dickstein and Bengio, 2016, Density estimation using Real NVP (arXiv:1605.08803)",
        "Kingma and Dhariwal, 2018, Glow (arXiv:1807.03039): actnorm, invertible 1x1 convolutions",
        "Dinh, Krueger and Bengio, 2014, NICE (arXiv:1410.8516), in prose",
        "Papamakarios et al., 2019, Normalizing flows for probabilistic modeling and inference (arXiv:1912.02762)",
        "Cornish et al., 2019, Relaxing bijectivity constraints with continuously indexed normalising flows "
        "(arXiv:1909.13833): the topology limit, or another source for it"],
       papers=["Dinh, Sohl-Dickstein and Bengio, 2016, Density estimation using Real NVP",
               "Kingma and Dhariwal, 2018, Glow: Generative Flow with Invertible 1x1 Convolutions"],
       figures=["chart: 1D change of variables: histogram of pushed samples against the formula",
                "schematic: an affine coupling layer, forward and inverse",
                "chart: learned density of the moons and of the ring (bridges visible)",
                "image grid: flow samples of digits beside PixelCNN samples"],
       lab=["lab/gradcheck.py (B1, frozen) for the Jacobian check"],
       data=TOY + "; " + DIGITS),

    ch(6, "project-a-vae-on-small-images", "Project: A VAE on Small Images", "project", 20,
       "Train a convolutional VAE on Fashion-MNIST, then ask it three questions: how well does it rebuild, how good are "
       "its samples, and where in its latent space do the samples come from? The best rebuilder draws the worst samples, "
       "because its codes leave holes the prior keeps sampling from.",
       ["The goal and the acceptance test", "Stage 1: a convolutional VAE", "Stage 2: rate and distortion",
        "Stage 3: the latent space, inspected", "Stage 4: holes in the prior", "Stage 5: trading rebuilds for samples",
        "Stage 6: the frozen module", "What this model cannot do"],
       ["rate (of a VAE)", "distortion (of a VAE)", "rate-distortion curve", "aggregate posterior", "prior hole"],
       ["variational autoencoder, active latent unit, beta-VAE, free bits (ch. 3)", "importance-weighted estimate (ch. 3)",
        "k-nearest neighbours (B2 ch. 11)", "t-SNE, UMAP, principal component analysis (B2 ch. 20)",
        "linear probe (B3 ch. 24)", "copy check (ch. 1)", "lab.genzoo's classifier as a feature reader (forward pointer: "
        "ch. 24 defines the Frechet distance it supports)"],
       ["s01_acceptance: the test first: rebuild error, classifier agreement of samples, a Frechet distance on our own "
        "classifier's features, and a copy check, each with a threshold",
        "s02_conv_vae: encoder and decoder with resize-convolutions, spatial latent 4x7x7: lab.vae.ConvVAE as it stands",
        "s03_train: train (cached, a few minutes): rate and distortion per epoch",
        "s04_beta_grid: five betas: the rate-distortion curve",
        "s05_latent_map: the encoder means of 10,000 test items in 2D (PCA, then UMAP), coloured by class",
        "s06_aggregate: the aggregate posterior against the prior: per-dimension moments, and a density ratio by a "
        "classifier between prior draws and posterior draws",
        "s07_holes: decode prior draws the classifier finds unlikely under the aggregate posterior: smudges",
        "s08_ex_post: sample from a Gaussian mixture fitted to the aggregate posterior instead of the prior",
        "s09_tradeoff: for each beta: rebuild error, sample quality with the prior and with the fitted mixture",
        "s10_acceptance_run: the acceptance test on the chosen model, and the mutant that fails it (a decoder that "
        "ignores z)",
        "s11_cannot: what it cannot do: fine texture, rare classes, sharp edges, counted"],
       ["wrong: the lowest rebuild error gives the worst samples (prior holes), shown by the classifier ratio",
        "wrong: an acceptance test on rebuilds alone passes a decoder that ignores its code (the mutant)"],
       "The VAE's operating point: from the rate-distortion curve and sample quality with two priors, to the named "
       "result, the beta and prior that a stated use (compression or generation) should pick, with the cost in rebuild "
       "error of each. Interview angles: rate and distortion; the aggregate posterior; why the best rebuilder samples "
       "worst; how to test a generative model before shipping it.",
       ["Alemi et al., 2018, Fixing a broken ELBO (arXiv:1711.00464): rate and distortion",
        "Rosca, Lakshminarayanan and Mohamed, 2018, Distribution matching in variational inference (arXiv:1802.06847): "
        "holes in the aggregate posterior, or Hoffman and Johnson 2016, ELBO surgery",
        "Ghosh et al., 2019, From variational to deterministic autoencoders (arXiv:1903.12436): ex-post density estimation"],
       figures=["schematic: the project's parts and the acceptance test",
                "chart: rate against distortion for five betas, with the chosen point",
                "chart: latent means of the test set in 2D, by class, with prior draws overlaid",
                "image grid: rebuilds, prior samples and mixture samples at two betas"],
       lab=["lab/vae.py ConvVAE and train_vae (stint) taught as they stand",
            "lab/genzoo.py (written with this chapter): fashion_classifier() for features and agreement"],
       data=FASHION),
]

PART_ADVERSARIES = [
    ch(7, "generative-adversarial-networks", "Generative Adversarial Networks", "lesson", 16,
       "A generator learns to draw the eight-Gaussian ring by fooling a classifier, and after a few thousand steps it "
       "draws one Gaussian, then another, then another, cycling round the ring while the losses look steady. On "
       "Fashion-MNIST the same game gives the sharpest samples of the book so far, and no likelihood at all.",
       ["A game instead of a likelihood", "The optimal discriminator", "What the game minimises", "Saturation and the "
        "non-saturating loss", "Mode collapse, first seen", "Image GANs and transposed convolutions", "No likelihood, "
        "no stopping rule"],
       ["generative adversarial network", "generator", "discriminator", "optimal discriminator", "non-saturating loss",
        "Jensen-Shannon divergence", "mode collapse", "transposed convolution", "checkerboard artefact"],
       ["minimax, zero-sum game (B2 ch. 2)", "Nash equilibrium (B4 ch. 24)", "logistic regression, sigmoid (B2 ch. 7)",
        "KL divergence (B1 ch. 24)", "self-play and last-iterate cycling (B4 ch. 24, which points here)",
        "implicit generative model, mode coverage (ch. 1)", "batch normalisation (B3 ch. 10)",
        "adversarial example (B18 ch. 8: another sense of adversarial; curate the links)"],
       ["s01_1d: a 1D generator and discriminator on a Gaussian target: the game, alternating steps",
        "s02_optimal: freeze the generator; train the discriminator to convergence; compare with p/(p+q) on a grid",
        "s03_js: the value at the optimum is 2 JS - log 4: computed from the densities, checked numerically",
        "s04_saturate: the original minimax generator loss with a confident discriminator: gradients vanish (printed)",
        "s05_nonsat: the non-saturating loss: learning resumes",
        "s06_ring: the same game on the eight-Gaussian ring: modes covered over training (cycling)",
        "s07_steps: discriminator steps per generator step, 1 against 5: coverage and stability",
        "s08_dcgan: a DCGAN on Fashion-MNIST with transposed convolutions (cached): samples every 1,000 steps",
        "s09_checker: Book 3's checkerboard measure on generated images: kernel 3 stride 2 against kernel 4 and "
        "resize-convolution (Book 3 found none in rebuilds; a generator has no target pixel)",
        "s10_losses: the two loss curves say nothing about sample quality: plotted against classifier agreement",
        "s11_copy: the copy check (ch. 1) on GAN samples"],
       ["nolearn: the saturating generator loss: vanishing gradient once the discriminator is confident",
        "wrong: mode collapse on the ring with steady-looking losses",
        "wrong: a checkerboard pattern from uneven transposed-convolution overlap (if the run shows it; else say so)"],
       "Reading a GAN run: from discriminator outputs, gradient norms, mode coverage and the JS value at the optimum, to "
       "the named result, the discriminator confidence at which the saturating loss stops teaching, and the coverage "
       "cycle's period on the ring. Interview angles: derive the optimal discriminator; why the non-saturating loss; "
       "why GAN losses don't tell you when to stop; mode collapse.",
       ["Goodfellow et al., 2014, Generative Adversarial Nets (arXiv:1406.2661)",
        "Radford, Metz and Chintala, 2015, DCGAN (arXiv:1511.06434)",
        "Odena, Dumoulin and Olah, 2016, Deconvolution and checkerboard artifacts (Distill; Book 3 ch. 23 cites it)"],
       papers=["Goodfellow et al., 2014, Generative Adversarial Nets"],
       figures=["chart: the 1D discriminator against p/(p+q) on a grid",
                "chart: ring samples at six training times (cycling)",
                "chart: discriminator and generator losses against classifier agreement over training",
                "image grid: DCGAN samples, and the checkerboard measure per kernel"],
       data=TOY + "; " + FASHION),

    ch(8, "stabilising-gans", "Stabilising GANs", "lesson", 16,
       "Two distributions on parallel lines a distance apart: the Jensen-Shannon divergence is log 2 whatever the "
       "distance, so a generator that moves towards the data learns nothing from it. The Wasserstein distance falls "
       "linearly as it moves. Building a critic that measures it needs a Lipschitz constraint, and the three ways of "
       "imposing one behave very differently.",
       ["When the divergence has no gradient", "The Wasserstein distance", "A critic and its constraint",
        "Weight clipping", "Gradient penalty", "Spectral normalisation and R1", "Style-based generators",
        "Truncation and mixing"],
       ["Wasserstein distance", "sliced Wasserstein distance", "Kantorovich-Rubinstein duality", "Lipschitz constant", "Wasserstein critic",
        "weight clipping", "gradient penalty", "spectral normalisation", "R1 penalty", "two time-scale update rule", "feature-matching loss",
        "mapping network", "style modulation", "truncation trick"],
       ["Jensen-Shannon divergence, generator, discriminator, mode collapse (ch. 7)", "power iteration, singular value "
        "(B1 ch. 6, 7)", "norm (B1 ch. 2)", "critic (B4 ch. 10: another sense; this chapter writes Wasserstein critic)",
        "layer and group normalisation (B3 ch. 10)", "convex function (B1 ch. 27)"],
       ["s01_lines: the parallel-lines example: JS, KL and Wasserstein as the offset shrinks, computed",
        "s02_w1_1d: the 1D Wasserstein distance from sorted samples; the dual's best 1-Lipschitz function",
        "s03_critic: a critic with weight clipping on the ring: the estimate and its capacity",
        "s04_clip_range: clipping too small or too large: critic collapses to a near-linear function or explodes",
        "s05_gp: the gradient penalty on interpolates: gradient norms pinned near 1",
        "s06_sn: spectral normalisation by one power iteration per step: each layer's top singular value printed",
        "s07_r1: the R1 penalty on real data, with the non-saturating loss",
        "s08_ttur: two learning rates for the two players",
        "s09_compare_ring: the five set-ups on the ring over three seeds: modes covered, high-quality share",
        "s10_style: a small style-based generator on Fashion-MNIST: mapping network, per-layer modulation (cached)",
        "s11_truncation: the truncation trick: quality against diversity as psi falls",
        "s12_mixing: style mixing between two codes at two layers: what each layer controls"],
       ["nolearn: JS between disjoint supports gives no signal (the lines)",
        "wrong: weight clipping at the wrong range gives a critic that cannot tell the modes apart",
        "crashes or nolearn: a gradient penalty computed without create_graph (no gradient through the penalty)"],
       "Which constraint, at what price: from critic estimates of a known Wasserstein distance, gradient norms, coverage "
       "over seeds and seconds per step, to the named result, a table of the three Lipschitz methods with the error of "
       "each critic against the true distance on the ring. Interview angles: why Wasserstein; Kantorovich-Rubinstein; "
       "gradient penalty vs spectral normalisation; what the truncation trick trades.",
       ["Arjovsky, Chintala and Bottou, 2017, Wasserstein GAN (arXiv:1701.07875)",
        "Gulrajani et al., 2017, Improved Training of Wasserstein GANs (arXiv:1704.00028)",
        "Karras, Laine and Aila, 2019, A Style-Based Generator Architecture for GANs (arXiv:1812.04948)",
        "Miyato et al., 2018, Spectral normalization for GANs (arXiv:1802.05957)",
        "Mescheder, Geiger and Nowozin, 2018, Which training methods for GANs do actually converge? (arXiv:1801.04406): R1",
        "Heusel et al., 2017 (arXiv:1706.08500): the two time-scale update rule (the same paper defines FID, ch. 24)",
        "Brock, Donahue and Simonyan, 2018, BigGAN (arXiv:1809.11096): truncation, in prose"],
       papers=["Arjovsky, Chintala and Bottou, 2017, Wasserstein GAN",
               "Gulrajani et al., 2017, Improved Training of Wasserstein GANs",
               "Karras, Laine and Aila, 2019, A Style-Based Generator Architecture for GANs"],
       figures=["chart: JS and Wasserstein against the offset of the parallel lines",
                "chart: critic gradient norms on interpolates, clipping against penalty",
                "chart: modes covered by set-up and seed (dots and means)",
                "image grid: truncation sweep and style-mixing grid"],
       data=TOY + "; " + FASHION),

    ch(9, "energy-based-models", "Energy-Based Models", "lesson", 15,
       "Write any network that outputs one number per input, call it an energy, and you have a density, up to a "
       "constant nobody can compute. Training needs samples from the model, which needs MCMC, which needs time. Run "
       "the sampler for too few steps and the model learns to make the sampler's job easy instead of matching the data.",
       ["An energy is a density up to a constant", "The gradient of the log-likelihood", "Langevin dynamics",
        "Contrastive divergence", "Persistent chains", "Short-run MCMC and what it learns", "Energies on images"],
       ["energy-based model", "energy function", "partition function", "Langevin dynamics", "contrastive divergence",
        "persistent contrastive divergence", "short-run MCMC"],
       ["Markov chain Monte Carlo, Metropolis-Hastings, burn-in, mixing (B2 ch. 25)", "Markov chain, stationary "
        "distribution (B1 ch. 9)", "gradient (B1 ch. 11)", "replay buffer (B4 ch. 7: reused here for persistent chains, "
        "without its pair)", "optimality variable, control as inference (B4 ch. 22: the energy view of a policy, recalled)",
        "log-sum-exp (B1 ch. 22)"],
       ["s01_energy: a 2D energy on a grid; the partition function by summation; the density it defines",
        "s02_grad: the log-likelihood gradient is data term minus model term; check on a grid model",
        "s03_langevin: unadjusted Langevin dynamics on a known energy (the ring mixture): samples against the truth, by "
        "step size",
        "s04_step_bias: too large a step: the sampler's distribution is wrong although it looks mixed",
        "s05_mh: Metropolis-adjusted Langevin removes the bias (B2 ch. 25's accept step, recalled)",
        "s06_cd: train an MLP energy on the ring with CD-k from data",
        "s07_pcd: persistent chains in a buffer with resets: train again",
        "s08_short_run: k = 10 short-run chains from noise: the model is a good sampler, not a good density (long-run "
        "chains drift off)",
        "s09_long_run: the same model's chains run 100 times longer: what the density really is",
        "s10_digits: an energy on 8x8 digits with short-run Langevin (Du and Mordatch's recipe, small)",
        "s11_denoise: the energy as a classifier of corruption: lower on clean digits than on noisy ones"],
       ["wrong: a Langevin step too large: a biased sampler that looks mixed",
        "wrong: short-run training: a model whose density disagrees with its own long-run samples",
        "nolearn or crashes: energies that drift to -infinity without regularisation (what prints decides)"],
       "The sampler is part of the model: from long- and short-run samples, the energy gap between data and samples and "
       "the Metropolis acceptance rate, to the named result, the step size and chain length at which this model's "
       "samples match its own density. Interview angles: the partition function; CD vs PCD; why short-run MCMC "
       "misleads; Langevin step size.",
       ["Du and Mordatch, 2019, Implicit Generation and Generalization in Energy-Based Models (arXiv:1903.08689)",
        "Hinton, 2002, Training products of experts by minimizing contrastive divergence (Neural Computation; record only "
        "unless an author copy is reachable)",
        "Tieleman, 2008, persistent contrastive divergence (ICML; record)",
        "Nijkamp et al., 2019, On learning non-convergent short-run MCMC (arXiv:1904.09770)",
        "Welling and Teh, 2011, SGLD (ICML), in prose",
        "LeCun et al., 2006, A tutorial on energy-based learning (author copy)"],
       papers=["Du and Mordatch, 2019, Implicit Generation and Generalization in Energy-Based Models"],
       figures=["chart: Langevin samples of the ring at three step sizes, against the true density",
                "chart: learned energy contours, CD against PCD",
                "chart: short-run against long-run samples of one model",
                "image grid: short-run digit samples"],
       data=TOY + "; " + DIGITS),

    ch(10, "score-matching", "Score Matching", "lesson", 16,
       "The score of a density, the gradient of its log, needs no normalising constant. A network can learn it without "
       "ever seeing a density, and Langevin dynamics can sample with it. Learned on clean data it is wrong everywhere "
       "the data is not, which is almost everywhere, and the sampler starts there. Add noise at many levels and the "
       "same network learns a score that works.",
       ["The score needs no constant", "Explicit and implicit score matching", "Denoising score matching",
        "Sliced score matching", "Why one noise level fails", "Many noise levels", "Annealed Langevin dynamics"],
       ["score (of a density)", "score matching", "denoising score matching", "sliced score matching",
        "noise-conditional score network", "annealed Langevin dynamics"],
       ["energy-based model, Langevin dynamics (ch. 9)", "partition function (ch. 9)", "Jacobian, Hessian trace "
        "(B1 ch. 13, 14)", "multivariate Gaussian (B1 ch. 18)", "denoising autoencoder (B3 ch. 23)",
        "Monte Carlo estimate (B1 ch. 20)"],
       ["s01_true_score: the exact score of the ring mixture from lab.toy2d, as arrows",
        "s02_explicit: regress a network on the true score (cheating: we know it here)",
        "s03_implicit: Hyvarinen's objective with the exact Jacobian trace: no true score needed; cost grows with "
        "dimension",
        "s04_sliced: sliced score matching with random projections: the trace by Hutchinson",
        "s05_dsm: denoising score matching: the target is -(x_noisy - x)/sigma^2; one line of loss",
        "s06_check: DSM's learned score against the exact noisy score lab.toy2d gives, by region",
        "s07_one_level: Langevin with a clean-data score from random starts: chains stuck between modes, wrong weights",
        "s08_weights: why: Langevin with an exact score still misweights separated modes in finite time (mixing)",
        "s09_levels: ten geometric noise levels and a noise-conditional network",
        "s10_annealed: annealed Langevin across levels: modes and weights recovered",
        "s11_digits: the same on 8x8 digits: samples by level"],
       ["wrong: score learned at one small noise level: accurate near data, wrong in the low-density regions where chains "
        "start",
        "wrong: Langevin with an exact score still gets mode weights wrong in finite time",
        "nolearn: denoising score matching with sigma too small: the target's variance explodes (what prints decides)"],
       "Where a score is right: from the learned score's error by distance to the data and the mode weights of annealed "
       "and plain Langevin, to the named result, the smallest number of noise levels that recovers the ring's mode "
       "weights within a stated error. Interview angles: why scores avoid the partition function; derive denoising "
       "score matching; why many noise levels.",
       ["Hyvarinen, 2005, Estimation of non-normalized statistical models by score matching (JMLR, open access)",
        "Vincent, 2011, A connection between score matching and denoising autoencoders (Neural Computation; record or "
        "author copy)",
        "Song, Garg, Shi and Ermon, 2019, Sliced score matching (arXiv:1905.07088)",
        "Song and Ermon, 2019, Generative Modeling by Estimating Gradients of the Data Distribution (arXiv:1907.05600)"],
       papers=["Hyvarinen, 2005, Estimation of Non-Normalized Statistical Models by Score Matching",
               "Song and Ermon, 2019, Generative Modeling by Estimating Gradients of the Data Distribution"],
       figures=["chart: exact and learned score fields on the ring (arrows)",
                "chart: score error against distance to the nearest mode, one level against many",
                "chart: annealed Langevin samples by noise level",
                "chart: mode weights recovered, plain against annealed Langevin"],
       data=TOY + "; " + DIGITS),

    ch(11, "project-cause-and-cure-mode-collapse", "Project: Cause and Cure Mode Collapse", "project", 20,
       "A GAN on a 5x5 grid of Gaussians recovers 6 of 25 modes. We make it collapse on purpose, write an audit that "
       "counts modes without looking at pictures, and then try every fix the literature offers, each on the same seeds. "
       "Some fixes work, some only work on one seed, and one moves the collapse somewhere the audit was not looking.",
       ["The goal and the acceptance test", "Stage 1: an audit of modes", "Stage 2: collapse on purpose",
        "Stage 3: one fix at a time", "Stage 4: seeds", "Stage 5: from points to images", "What the audit cannot see"],
       ["modes recovered", "high-quality sample share", "minibatch standard deviation", "unrolled GAN"],
       ["mode collapse, discriminator, generator (ch. 7)", "gradient penalty, spectral normalisation, R1 penalty, two "
        "time-scale update rule (ch. 8)", "seed variance, ablation study (B11 ch. 18; B4 ch. 8)", "paired test, "
        "multiple comparisons (B11 ch. 2)", "data augmentation (B3 ch. 13)", "lab.evalstats (B11)"],
       ["s01_acceptance: the test first: modes recovered >= 23 of 25 and high-quality share >= 0.9 on 5 of 5 seeds",
        "s02_audit: assign samples to the nearest mode within 3 standard deviations: counts, share, and the audit's own "
        "check on true samples",
        "s03_collapse: a plain GAN with a small generator and a fast discriminator: the collapse, on five seeds",
        "s04_cause: which knob causes it: discriminator steps, learning rates, batch size, each moved alone",
        "s05_fixes: non-saturating loss, gradient penalty, spectral normalisation, R1, TTUR, minibatch standard "
        "deviation, unrolling, larger batch: each alone, five seeds, common random numbers (cached)",
        "s06_table: modes recovered and quality share per fix, with seed spread and paired tests against the baseline",
        "s07_combine: the best two fixes together",
        "s08_images: the same audit on Fashion-MNIST via our classifier's predicted classes: classes recovered and "
        "within-class diversity",
        "s09_hidden: a fix that recovers all ten classes but collapses within a class: the audit extended to "
        "within-class spread",
        "s10_acceptance_run: the acceptance test on the chosen recipe, and a mutant (audit with a radius of 10 "
        "standard deviations) that passes a collapsed model"],
       ["wrong: an audit radius so wide that a collapsed model passes (the mutant)",
        "wrong: a fix that looks decisive on one seed and is noise over five",
        "wrong: class coverage complete, within-class collapse unseen"],
       "A fix worth claiming: from modes recovered over five seeds per fix and paired tests with a correction for the "
       "number of fixes tried, to the named result, the fixes that survive correction and the seeds a claim of one more "
       "mode needs. Interview angles: how to measure mode collapse without pictures; which fix you try first and why; "
       "why one seed is not evidence.",
       ["Metz et al., 2016, Unrolled Generative Adversarial Networks (arXiv:1611.02163): the 2D grid and ring audits",
        "Srivastava et al., 2017, VEEGAN (arXiv:1705.07761): modes recovered, high-quality samples",
        "Karras et al., 2017, Progressive Growing of GANs (arXiv:1710.10196): minibatch standard deviation",
        "Salimans et al., 2016, Improved Techniques for Training GANs (arXiv:1606.03498): minibatch discrimination",
        "Lucic et al., 2018, Are GANs Created Equal? (arXiv:1711.10337): seeds and budgets matter as much as the method",
        "Zhao et al., 2020, Differentiable augmentation (arXiv:2006.10738), in prose"],
       figures=["schematic: the audit (nearest mode, radius, counts)",
                "chart: samples of the collapsed and the fixed model on the grid",
                "chart: modes recovered per fix, five seeds each, with means",
                "image grid: class-complete but within-class collapsed samples against a diverse model"],
       lab=["lab/toy2d.py modes_covered (stint)", "lab/genzoo.py fashion_classifier (ch. 6)", "lab/evalstats (B11, frozen)"],
       data=TOY + "; " + FASHION),
]

PART_DIFFUSION = [
    ch(12, "denoising-diffusion", "Denoising Diffusion", "lesson", 18,
       "Add a little noise to 2,000 points, a thousand times, and they become a Gaussian blob. Train a small network to "
       "guess the noise that was added, and run the thousand steps backwards from a fresh blob: the eight Gaussians "
       "come back, with their weights. Forget to tell the network which step it is at, and it learns the average step "
       "and draws a smear.",
       ["Destroying data slowly", "The forward process in closed form", "Reversing one step", "Predicting the noise",
        "Training", "Sampling, step by step", "The loss as a bound", "What to predict"],
       ["diffusion model", "forward process", "reverse process", "noise schedule", "signal-to-noise ratio (of a "
        "diffusion step)", "noise prediction", "ancestral sampling"],
       ["denoising score matching, score (of a density) (ch. 10)", "evidence lower bound (B2 ch. 21)",
        "Markov chain (B1 ch. 9)", "multivariate Gaussian, conditional distribution (B1 ch. 18)", "KL divergence (B1 ch. 24)",
        "sinusoidal position embedding (B5 ch. 9: reused for the step)", "variational autoencoder (ch. 3)",
        "learning-rate schedule (B3 ch. 12: a noise schedule is another kind)"],
       ["s01_forward: noise the ring step by step with a linear schedule; print mean, variance at chosen steps",
        "s02_closed_form: q(x_t | x_0) in one draw: alpha-bar; check it against the step-by-step chain",
        "s03_snr: the signal-to-noise ratio along the schedule; where the information goes",
        "s04_posterior: q(x_{t-1} | x_t, x_0): its mean and variance, checked by simulation",
        "s05_network: an MLP that reads x_t and an embedding of t and outputs noise",
        "s06_train: the simple loss: mean squared error on the noise; loss by t",
        "s07_sample: ancestral sampling from T down to 1: the ring returns; mode weights",
        "s08_no_t: drop the step from the network's input: it trains, and samples a smear",
        "s09_steps_seen: snapshots of the reverse chain at ten steps (the figure the chapter is built around)",
        "s10_bound: the variational bound term by term; the simple loss as a reweighting of it",
        "s11_targets: predict x_0 or v instead of the noise: losses differ, samples compare",
        "s12_lab: lab.diffusion's q_sample, diffusion_loss and ddpm_sample give the same results on the same seed"],
       ["wrong: the network is not told t: it trains and draws a smear",
        "wrong: a sign or square-root slip in the forward closed form (alpha-bar used where its root belongs): samples "
        "shrink or spread (what prints decides)",
        "nolearn: x_0 prediction without clipping at high noise: the samples overshoot (or say what prints)"],
       "Reading a diffusion run: from the schedule's signal-to-noise ratios, the loss by step and the reverse chain's "
       "statistics, to the named result, the share of steps that carry the learning and the mode weights recovered "
       "against the truth. Interview angles: derive q(x_t | x_0); why predict noise; what the step embedding does; how "
       "diffusion relates to score matching.",
       ["Ho, Jain and Abbeel, 2020, Denoising Diffusion Probabilistic Models (arXiv:2006.11239)",
        "Sohl-Dickstein et al., 2015, Deep unsupervised learning using nonequilibrium thermodynamics (arXiv:1503.03585)",
        "Salimans and Ho, 2022, progressive distillation (arXiv:2202.00512): v-prediction, in prose",
        "Kingma et al., 2021, Variational diffusion models (arXiv:2107.00630): the SNR view, in prose"],
       papers=["Ho, Jain and Abbeel, 2020, Denoising Diffusion Probabilistic Models"],
       figures=["chart: the forward process on the ring at six steps",
                "chart: log signal-to-noise ratio along the linear and cosine schedules",
                "chart: the reverse chain at six steps, from the blob back to the ring",
                "chart: training loss by step t"],
       lab=["lab/diffusion.py (stint): linear_schedule, cosine_schedule, q_sample, diffusion_loss, ddpm_sample",
            "lab/denoisers.py (stint): time_embedding, MLPDenoiser"]),

    ch(13, "the-sde-view", "The SDE View", "lesson", 16,
       "Let the thousand steps become infinitely many and the forward process becomes a stochastic differential "
       "equation. Simulate it on one dimension and the histogram of 100,000 particles follows a partial differential "
       "equation we can solve on a grid. Run the reverse equation with the exact score of the data and the data comes "
       "back; drop the noise from it and you get the same marginals from a deterministic ODE.",
       ["From steps to time", "Brownian motion by simulation", "Stochastic differential equations", "Euler-Maruyama",
        "The Fokker-Planck equation", "Variance preserving and variance exploding", "The reverse-time SDE",
        "The probability flow ODE"],
       ["Brownian motion", "stochastic differential equation", "drift (of an SDE)", "diffusion coefficient",
        "Euler-Maruyama method", "Fokker-Planck equation", "Ornstein-Uhlenbeck process", "variance-preserving SDE",
        "variance-exploding SDE", "reverse-time SDE", "probability flow ODE"],
       ["diffusion model, forward process, noise schedule (ch. 12)", "score (of a density), annealed Langevin dynamics "
        "(ch. 10)", "Gaussian distribution (B1 ch. 18)", "derivative, finite difference (B1 ch. 10)",
        "partial derivative (B1 ch. 11)", "central limit theorem (B1 ch. 20)"],
       ["s01_brownian: a random walk with shrinking steps: variance grows linearly in time; increments independent",
        "s02_sde: dx = f dt + g dW by Euler-Maruyama in 1D: an Ornstein-Uhlenbeck process; mean and variance against "
        "the closed form",
        "s03_step_size: halving dt: weak error falls; the scheme's order measured",
        "s04_fokker_planck: solve the Fokker-Planck PDE on a grid by finite differences; compare with the histogram of "
        "100,000 simulated particles",
        "s05_vp_ve: the DDPM chain as a VP SDE in the limit; the NCSN noise levels as a VE SDE; their marginals",
        "s06_reverse: the reverse-time SDE driven by the exact score of a 1D mixture (no learning): the mixture returns",
        "s07_wrong_sign: the reverse SDE with the score's sign flipped, or the drift not reversed: mass leaves the modes",
        "s08_pf_ode: the probability flow ODE with the same exact score: same marginals (histograms), deterministic paths",
        "s09_paths: SDE paths against ODE paths from the same start points (figure)",
        "s10_learned: replace the exact score by ch. 12's trained network (via noise prediction): the 2D ring by SDE "
        "and by ODE",
        "s11_likelihood: the ODE gives a log-likelihood by integrating the divergence (exact trace in 2D); compare with "
        "the truth"],
       ["wrong: an Euler-Maruyama step that scales the noise by dt instead of sqrt(dt): the variance vanishes as dt "
        "shrinks",
        "wrong: the reverse SDE with the wrong sign on the score term: the data does not come back",
        "wrong: Fokker-Planck on too coarse a grid: mass not conserved (printed)"],
       "Same marginals, different paths: from histograms of the reverse SDE and the ODE against the Fokker-Planck "
       "solution and the exact likelihood, to the named result, the step count at which each reaches a stated error "
       "on the 1D mixture. Interview angles: Euler-Maruyama and why sqrt(dt); what Fokker-Planck says; reverse SDE vs "
       "probability flow ODE; how an ODE gives a likelihood.",
       ["Song et al., 2021, Score-Based Generative Modeling through Stochastic Differential Equations (arXiv:2011.13456)",
        "Anderson, 1982, Reverse-time diffusion equation models (Stochastic Processes and their Applications; record)",
        "Kloeden and Platen, 1992, Numerical solution of SDEs (book; record only), or an open lecture source for the "
        "scheme's orders",
        "Chen et al., 2018, Neural ODEs (arXiv:1806.07366): the instantaneous change of variables, in prose"],
       papers=["Song et al., 2021, Score-Based Generative Modeling through Stochastic Differential Equations"],
       figures=["chart: Ornstein-Uhlenbeck histograms against the Fokker-Planck solution at three times",
                "chart: weak error against dt (log-log), with the fitted order",
                "chart: reverse SDE and ODE paths from the same starts",
                "chart: final histograms of SDE, ODE and the true mixture"]),

    ch(14, "samplers", "Samplers", "lesson", 16,
       "Chapter 12's sampler takes a thousand network calls. DDIM takes 50 with the same network and no retraining, and "
       "at 10 calls it still draws digits that a classifier reads. Below that, every sampler breaks, but they break "
       "differently, and the order of samplers at 10 calls is not their order at 100.",
       ["Why a thousand steps", "DDIM: a non-Markov forward process", "Deterministic sampling", "Stochasticity, eta",
        "Higher-order ODE solvers", "Where to put the steps", "Step count against quality", "Choosing a sampler"],
       ["DDIM", "deterministic sampler", "number of function evaluations", "discretisation error (of a sampler)",
        "Heun's method", "sampling time grid"],
       ["diffusion model, ancestral sampling, noise prediction (ch. 12)", "probability flow ODE, Euler-Maruyama method "
        "(ch. 13)", "sliced Wasserstein distance (ch. 8; lab.genmetrics)",
        "Frechet distance on our classifier's features (forward pointer: ch. 24 defines FID)"],
       ["s01_baseline: ch. 12's ring model, ancestral sampling at 1,000, 100 and 10 steps: sliced Wasserstein to the truth",
        "s02_skip: naive step skipping in ancestral sampling: wrong variances, samples too noisy",
        "s03_ddim: the DDIM update: predict x_0, re-noise deterministically; 50 steps",
        "s04_same_marginals: DDIM at eta = 1 matches DDPM's marginals; eta = 0 is the probability flow ODE's Euler step",
        "s05_euler_heun: Euler against Heun on the ODE in sigma: error against network calls",
        "s06_time_grid: uniform against Karras's rho = 7 grid: where the error is made",
        "s07_digits: the same samplers on a Fashion-MNIST or digit model (cached): classifier agreement and a Frechet "
        "distance on our features, by call count",
        "s08_crossing: the sampler ranking at 10 calls against at 100: they cross (or not: what prints decides)",
        "s09_eta_sweep: eta from 0 to 1 at fixed calls: stochasticity corrects early errors at a price",
        "s10_determinism: one noise, two runs, two thread counts: DDIM's output is a function of its starting noise",
        "s11_lab: lab.diffusion.ddim_sample and lab.flowmatch.ode_sample reproduce the chapter's samplers"],
       ["wrong: skipping steps in the ancestral sampler without recomputing the variances",
        "wrong: a time grid that spends its steps at low noise: good-looking samples, wrong mode weights",
        "crashes or wrong: a time grid that ends at sigma = 0 with a division by sigma (what prints decides)"],
       "A sampling budget: from error against network calls for four samplers on two problems, to the named result, the "
       "fewest calls each sampler needs for a stated quality, and the crossing point of their rankings. Interview "
       "angles: why DDIM needs no retraining; eta; why Heun; how to choose step placement.",
       ["Song, Meng and Ermon, 2020, Denoising Diffusion Implicit Models (arXiv:2010.02502)",
        "Karras, Aittala, Aila and Laine, 2022, Elucidating the Design Space of Diffusion-Based Generative Models "
        "(arXiv:2206.00364)",
        "Lu et al., 2022, DPM-Solver (arXiv:2206.00927), in prose",
        "dated: default samplers and step counts in public image tools' documentation; not reproduced"],
       papers=["Song, Meng and Ermon, 2020, Denoising Diffusion Implicit Models",
               "Karras, Aittala, Aila and Laine, 2022, Elucidating the Design Space of Diffusion-Based Generative Models"],
       figures=["chart: sliced Wasserstein against network calls, four samplers (log x)",
                "chart: per-step discretisation error along uniform and rho grids",
                "image grid: one starting noise sampled at 5, 10, 20, 50 and 1,000 calls",
                "chart: classifier agreement against calls on images"],
       lab=["lab/diffusion.py ddim_sample (stint)", "lab/flowmatch.py ode_sample (stint)",
            "lab/genmetrics.py sliced_wasserstein, frechet_distance (stint)"],
       data=TOY + "; " + FASHION),

    ch(15, "flow-matching", "Flow Matching", "lesson", 16,
       "Draw a straight line from each noise point to a data point and train a network to predict the direction of "
       "travel. The lines cross, so the network learns their average, and that average carries the whole noise "
       "distribution onto the data. The training loss is ten lines, it never reaches zero, and that is correct.",
       ["A velocity field moves a distribution", "Probability paths", "The marginal velocity", "Conditional flow "
        "matching", "Why the loss never reaches zero", "Sampling by ODE", "Diffusion as a flow", "Images"],
       ["velocity field", "continuous normalising flow", "probability path", "flow matching",
        "conditional flow matching", "marginal velocity field"],
       ["normalising flow, change-of-variables formula (ch. 5)", "probability flow ODE, Fokker-Planck equation (ch. 13)",
        "number of function evaluations, Heun's method (ch. 14)", "noise prediction (ch. 12)",
        "irreducible error (B2 ch. 8: the floor of the regression)"],
       ["s01_velocity: a hand-written velocity field moving a Gaussian; particles by Euler; the continuity equation checked",
        "s02_cnf: training a continuous flow by likelihood needs the divergence integral: slow (timed, 2D)",
        "s03_paths: linear interpolation between noise and data: the conditional path and its velocity",
        "s04_cfm: the conditional flow matching loss on the ring: ten lines",
        "s05_floor: the loss's floor is the variance of the conditional velocity: computed by Monte Carlo, the training "
        "loss approaches it",
        "s06_marginal: the learned field against the exact marginal velocity (computable for a Gaussian mixture)",
        "s07_sample: Euler and Heun sampling at 100, 20 and 5 steps",
        "s08_wrong_target: regressing on the marginal path's endpoint instead of the velocity: a field that sends "
        "everything to the mean",
        "s09_vp_path: the variance-preserving path: flow matching recovers the probability flow ODE of ch. 13",
        "s10_t_sampling: uniform against logit-normal times: where the loss is spent",
        "s11_images: the same ten lines with lab.denoisers.UNet on Fashion-MNIST (cached): samples by step count",
        "s12_lab: lab.flowmatch.fm_loss and ode_sample on the same seed"],
       ["wrong: reading the non-zero loss floor as underfitting and enlarging the network (the floor is irreducible)",
        "wrong: a velocity with the wrong time direction (data at t = 1 in one place, t = 0 in another): samples are noise",
        "wrong: the endpoint target in place of the velocity"],
       "A loss that cannot reach zero: from the Monte Carlo floor, the training loss and the field's error against the "
       "exact marginal velocity, to the named result, the gap between loss and floor that predicts sample quality on the "
       "ring. Interview angles: why conditional flow matching gives the marginal field; why the loss has a floor; flow "
       "matching vs diffusion.",
       ["Lipman et al., 2022, Flow Matching for Generative Modeling (arXiv:2210.02747)",
        "Albergo and Vanden-Eijnden, 2022, Building normalizing flows with stochastic interpolants (arXiv:2209.15571)",
        "Liu, Gong and Liu, 2022 (arXiv:2209.03003): same objective, ch. 16's paper",
        "Esser et al., 2024, Scaling rectified flow transformers (arXiv:2403.03206): logit-normal time sampling, in prose"],
       papers=["Lipman et al., 2022, Flow Matching for Generative Modeling"],
       figures=["chart: straight conditional paths crossing, and the learned marginal field",
                "chart: training loss against the computed floor",
                "chart: samples at 100, 20 and 5 Euler steps",
                "image grid: flow-matching samples of Fashion-MNIST by step count"],
       lab=["lab/flowmatch.py (stint): linear_path, fm_loss, ode_sample", "lab/denoisers.py UNet (stint)"],
       data=TOY + "; " + FASHION),

    ch(16, "straighter-and-faster-paths", "Straighter and Faster Paths", "lesson", 15,
       "Flow matching's paths are straight for each pair of points and curved on average, so one Euler step lands in "
       "the wrong place. Train a second flow on the pairs the first one produces and its paths straighten: one step "
       "nearly works. A consistency model goes further and learns to jump from any point on a path to its end.",
       ["Why one step fails", "Couplings", "Rectified flow and reflow", "Measuring straightness",
        "Distillation into few steps", "Consistency models", "Training without a teacher", "What few steps cost"],
       ["coupling (of two distributions)", "rectified flow", "reflow", "straightness (of a flow)", "consistency model",
        "consistency distillation", "consistency training"],
       ["flow matching, velocity field (ch. 15)", "DDIM, number of function evaluations (ch. 14)",
        "knowledge distillation, teacher model, student model (B9 ch. 27)", "exponential moving average (B3 ch. 11)",
        "probability flow ODE (ch. 13)", "Wasserstein distance (ch. 8)"],
       ["s01_one_step: ch. 15's ring flow sampled in 1, 2, 4 and 100 Euler steps",
        "s02_crossing: count crossings of independent pairs' straight lines; the marginal paths' curvature",
        "s03_straightness: Liu's straightness measure along sampled paths",
        "s04_reflow: draw 10,000 (noise, sample) pairs from the flow; train a new flow on them",
        "s05_straighter: straightness and one-step error after one and two reflows",
        "s06_bias: reflow compounds the first flow's errors: sliced Wasserstein to the truth, not to the teacher",
        "s07_minibatch_ot: pair noise and data by an optimal assignment within each minibatch instead (scipy's "
        "linear_sum_assignment)",
        "s08_cd: consistency distillation from ch. 15's flow: f(x_t, t) trained to agree with f at the next ODE step",
        "s09_ct: consistency training without a teacher",
        "s10_collapse: consistency training with the target network not held back (no EMA, no stop-gradient): it "
        "collapses to a constant",
        "s11_compare: one- and two-step quality of every method, and training cost in network calls"],
       ["wrong: judging reflow against the teacher's samples instead of the data: compounded error looks like success",
        "wrong: consistency training whose target moves with the student: collapse to a constant output",
        "wrong: a one-step sampler that drops a mode (what prints decides)"],
       "What a step is worth: from one-, two- and many-step errors, straightness and training cost of reflow, minibatch "
       "optimal transport and consistency models, to the named result, the training calls each method spends to remove "
       "one sampling call. Interview angles: why paths cross; what reflow does; consistency models vs distillation.",
       ["Liu, Gong and Liu, 2022, Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow "
        "(arXiv:2209.03003)",
        "Song, Dhariwal, Chen and Sutskever, 2023, Consistency Models (arXiv:2303.01469)",
        "Tong et al., 2023, Improving and generalizing flow-based generative models with minibatch optimal transport "
        "(arXiv:2302.00482)",
        "Salimans and Ho, 2022, Progressive distillation (arXiv:2202.00512), in prose",
        "Song and Dhariwal, 2023, Improved techniques for training consistency models (arXiv:2310.14189), in prose"],
       papers=["Liu, Gong and Liu, 2022, Flow Straight and Fast: Rectified Flow",
               "Song, Dhariwal, Chen and Sutskever, 2023, Consistency Models"],
       figures=["chart: sampled paths before and after reflow",
                "chart: one-step samples of flow, reflow, minibatch OT and consistency model",
                "chart: error against sampling calls for each method (log x)"],
       lab=["lab/flowmatch.py reflow_pairs, straightness (stint)"]),

    ch(17, "discrete-diffusion", "Discrete Diffusion", "lesson", 15,
       "Gaussian noise means nothing for words or for 17 grey levels. Replace it by a Markov chain that masks tokens "
       "one by one, and the reverse model is Book 5's mask-predict with a training objective that bounds the "
       "likelihood. The bound lets us compare it with an autoregressive model on the same text, in the same nats.",
       ["Noise for discrete data", "Transition matrices", "Absorbing and uniform noise", "The bound on the "
        "likelihood", "A masked diffusion model of text", "Sampling schedules", "Against an autoregressive model"],
       ["discrete diffusion", "transition matrix (of a discrete diffusion)", "absorbing-state diffusion",
        "uniform-noise diffusion", "masked diffusion model"],
       ["autoregressive model, mask-predict, iterative refinement, non-autoregressive decoder (B5 ch. 23)",
        "masked language model (B5 ch. 22)", "stochastic matrix, Markov chain (B1 ch. 9)", "token, vocabulary, tokeniser "
        "(B5 ch. 3)", "evidence lower bound (B2 ch. 21)", "bits per character (B5 ch. 25)", "forward process, reverse "
        "process (ch. 12)", "lab.corpus (B5)"],
       ["s01_matrix: forward transition matrices on 17 grey levels: uniform and absorbing; marginals after t steps",
        "s02_closed_form: the t-step matrix as a product, and in closed form for both kinds",
        "s03_digits: absorbing diffusion on 8x8 digits: a small transformer predicts masked pixels; samples",
        "s04_bound: the bound as a weighted sum of masked cross-entropies (MDLM's form): computed on held-out digits, in "
        "bits per dimension, beside ch. 2's PixelCNN",
        "s05_uniform: uniform noise on the same digits: bound and samples (B5 ch. 23 compared the two on text; here the "
        "bound decides)",
        "s06_text: a masked diffusion model of our corpus at the character or token level, BASE-sized at most (cached)",
        "s07_text_bound: its bound in bits per character against an autoregressive model of the same size and steps",
        "s08_unweighted: training without the bound's weights (Book 5's mask-predict loss): the bound gets worse",
        "s09_schedules: sampling with 8, 32 and 128 unmasking steps: bound fixed, sample quality by a 3-gram check",
        "s10_parallel: unmask many tokens per step: incoherent pairs (two positions chosen independently)",
        "s11_lab: lab.maskdiff as written with this chapter"],
       ["wrong: reporting the unweighted masked loss as a likelihood: a number not comparable with the AR model's",
        "wrong: too many tokens unmasked per step: each position plausible, pairs incoherent",
        "crashes or wrong: a transition matrix whose rows do not sum to 1 (what prints decides)"],
       "One currency for two kinds of model: from the bound in bits per character, the AR model's loss and the "
       "sampling steps of each, to the named result, the likelihood gap and the speed-up per step at which the "
       "masked model's samples stay coherent. Interview angles: absorbing vs uniform noise; why the bound's weights "
       "matter; when parallel unmasking breaks.",
       ["Austin et al., 2021, Structured Denoising Diffusion Models in Discrete State-Spaces (arXiv:2107.03006)",
        "Sahoo et al., 2024, Simple and effective masked diffusion language models (arXiv:2406.07524)",
        "Shi et al., 2024, Simplified and generalized masked diffusion (arXiv:2406.04329), in prose",
        "Lou, Meng and Ermon, 2023, SEDD (arXiv:2310.16834), in prose",
        "dated: text diffusion models reported since Book 5 ch. 23's box (keep consistent with it); not reproduced"],
       papers=["Austin et al., 2021, Structured Denoising Diffusion Models in Discrete State-Spaces"],
       figures=["chart: marginals of a grey level under uniform and absorbing noise over time",
                "image grid: digit samples at 4, 16 and 64 unmasking steps",
                "chart: bits per character of the masked and AR models against training steps"],
       lab=["lab/maskdiff.py (written with this chapter): mask_forward, maskdiff_loss, maskdiff_sample"],
       data=DIGITS + "; " + CORPUS),

    ch(18, "project-from-points-to-small-images", "Project: From Points to Small Images", "project", 20,
       "One diffusion codebase, written once for 2D points, should train on 28x28 images by changing the network and "
       "nothing else. It does, and the samples look reasonable. They are also all too dark, by an amount nobody would "
       "notice by eye, because the noise schedule we copied ends with a signal the model learned to rely on.",
       ["The goal and the acceptance test", "Stage 1: a codebase for any shape", "Stage 2: points again",
        "Stage 3: small images", "Stage 4: a schedule bug, planted", "Stage 5: finding it with a test",
        "Stage 6: the fix", "What this model cannot do"],
       ["terminal signal-to-noise ratio", "prior mismatch"],
       ["diffusion model, noise schedule, signal-to-noise ratio (of a diffusion step) (ch. 12)", "DDIM (ch. 14)",
        "flow matching (ch. 15)", "mutant test (B1 ch. 15)", "golden output, property-based test (B8 ch. 24)",
        "lab.diffusion, lab.denoisers, lab.gentrain (stint)", "Frechet distance on our features (ch. 24, forward)"],
       ["s01_acceptance: the test first: ring mode weights, image classifier agreement, mean pixel brightness of samples "
        "against data, and the schedule's terminal SNR, each with a threshold",
        "s02_shapes: one training loop for tensors of any shape, written on lab.diffusion and lab.gentrain",
        "s03_points: the ring again through the general loop: matches ch. 12",
        "s04_images: Fashion-MNIST with lab.denoisers.UNet, cached run: loss, samples",
        "s05_planted: the planted bug: a schedule built for T = 1,000 reused at T = 100 (betas not rescaled), so the last "
        "step still holds signal",
        "s06_symptom: samples look fine; mean brightness and per-class frequencies are off; the acceptance test fails one "
        "line",
        "s07_find: the test that catches it before training: KL from q(x_T | x_0) to N(0, I) on real data",
        "s08_fix: rescale the schedule (or zero terminal SNR); retrain; brightness restored",
        "s09_flow: the same codebase with flow matching instead: one switch",
        "s10_acceptance_run: the full acceptance test, and its mutant (a schedule with terminal SNR 0.01) caught",
        "s11_cannot: what the model cannot do at this size: counted failures by class"],
       ["wrong: the planted schedule bug: plausible samples, biased brightness and class frequencies",
        "wrong: a test of loss and samples by eye passes the buggy model"],
       "Auditing a noise schedule: from terminal SNRs, prior KLs and sample brightness of four schedules, to the named "
       "result, the largest terminal SNR this model tolerates before its samples drift by a stated amount. Interview "
       "angles: what can go wrong when porting a schedule; how to test a diffusion codebase before training; why "
       "samples that look right can be biased.",
       ["Lin et al., 2023, Common diffusion noise schedules and sample steps are flawed (arXiv:2305.08891)",
        "Nichol and Dhariwal, 2021, Improved DDPM (arXiv:2102.09672): the cosine schedule",
        "Chen, 2023, On the importance of noise scheduling for diffusion models (arXiv:2301.10972), in prose"],
       figures=["schematic: the codebase's parts (data, schedule, network, loss, sampler) and what changes from points to "
                "images",
                "chart: log SNR of the correct and the buggy schedule, with the terminal value marked",
                "chart: mean brightness of samples against data, buggy and fixed",
                "image grid: samples of the buggy and fixed models from the same noise"],
       lab=["lab/diffusion.py, lab/denoisers.py, lab/gentrain.py (stint), taught as they stand"],
       data=TOY + "; " + FASHION),
]

PART_SYSTEMS = [
    ch(19, "latent-diffusion", "Latent Diffusion", "lesson", 16,
       "A pixel-space diffusion model of 28x28 items spends most of its training on detail a classifier cannot see. "
       "Train a VAE first, diffuse its 4x7x7 latents instead, and each step costs a fraction as much for samples that "
       "score about the same. Forget to rescale the latents and the noise schedule is wrong for them by a large factor.",
       ["Where the bits go", "Perceptual and semantic compression", "A first-stage autoencoder", "Diffusing latents",
        "The scale factor", "Cost per step", "What the decoder limits"],
       ["latent diffusion model", "first-stage autoencoder", "latent scale factor", "perceptual compression"],
       ["variational autoencoder, beta-VAE (ch. 3)", "rate, distortion (ch. 6)", "VQ-VAE codebook (ch. 4)",
        "diffusion model, signal-to-noise ratio (ch. 12)", "terminal signal-to-noise ratio (ch. 18)",
        "FLOP, resource accounting (B5 ch. 12)", "lab.vae, lab.genzoo (ch. 6)"],
       ["s01_bits: rate-distortion of ch. 6's VAE: how few latent numbers keep what our classifier reads",
        "s02_first_stage: lab.genzoo's cached ConvVAE at 4x7x7, lightly regularised (small beta)",
        "s03_latents: latent statistics: mean, spread per channel",
        "s04_unscaled: diffuse raw latents with the image schedule: the effective SNR is off; samples poor",
        "s05_scale: the scale factor 1/std (LDM's choice): retrain; samples decoded",
        "s06_cost: FLOPs and seconds per training step, pixel against latent (lab.accounting style counts)",
        "s07_quality: classifier agreement and a Frechet distance on our features, pixel against latent at equal "
        "compute (cached)",
        "s08_ceiling: the decoder's own reconstruction error is a floor for the latent model: measured",
        "s09_kl_weight: first stages with three KL weights: latent smoothness against reconstruction, and what the "
        "diffusion model makes of each",
        "s10_vq_first_stage: ch. 4's VQ-VAE as the first stage instead (continuous diffusion on pre-quantisation codes)"],
       ["wrong: latents diffused without rescaling: the schedule's SNR is wrong for their spread",
        "wrong: a first stage with no KL weight: latents with a few huge values the diffusion model cannot reach"],
       "A compute budget for two stages: from FLOPs per step, sample quality at equal compute and the decoder's floor, "
       "to the named result, the compression factor at which latent diffusion stops paying on these images. Interview "
       "angles: why diffuse in latent space; the scale factor; what the first stage limits.",
       ["Rombach et al., 2022, High-Resolution Image Synthesis with Latent Diffusion Models (arXiv:2112.10752)",
        "Vahdat, Kreis and Kautz, 2021, Score-based generative modeling in latent space (arXiv:2106.05931), in prose",
        "dated: latent shapes and channel counts in public image models' reports; not reproduced"],
       papers=["Rombach et al., 2022, High-Resolution Image Synthesis with Latent Diffusion Models"],
       figures=["schematic: first stage, latent diffusion, decoder, with tensor shapes",
                "chart: per-channel latent spread before and after scaling",
                "chart: quality against training compute, pixel against latent",
                "image grid: pixel and latent samples at equal compute"],
       lab=["lab/vae.py ConvVAE, latent_scale (stint)", "lab/genzoo.py fashion_vae (written with ch. 6 or here)"],
       data=FASHION),

    ch(20, "u-nets-and-diffusion-transformers", "U-Nets and Diffusion Transformers", "lesson", 16,
       "The same diffusion objective, two backbones. A U-Net carries the image's own resolution through skip "
       "connections; a transformer cuts it into patches and sees them all at once. At our size the U-Net wins per "
       "FLOP. The transformer's conditioning layer matters more than its depth: one initialised to zero trains, one "
       "initialised at random lags.",
       ["What a denoiser needs", "The U-Net", "Skip connections that concatenate", "Telling the network the time",
        "Patches", "The diffusion transformer", "Conditioning by modulation", "Comparing at equal compute"],
       ["U-Net", "time embedding", "feature-wise linear modulation", "patch embedding", "diffusion transformer",
        "adaptive layer normalisation", "adaLN-Zero"],
       ["convolution, receptive field (B3 ch. 16)", "residual block (B3 ch. 17)", "group normalisation, layer "
        "normalisation (B3 ch. 10)", "self-attention, multi-head attention (B3 ch. 19)", "transformer block, "
        "pre-normalisation (B5 ch. 8)", "sinusoidal position embedding (B5 ch. 9)", "FLOP (B5 ch. 12)",
        "vision transformer (B13 ch. 20, forward pointer: this chapter's patch embedding is recalled there)",
        "FlashAttention (Book 7 ch. 9-11, reserved: named only)"],
       ["s01_needs: what the denoiser must do at high and low noise: global layout against local detail",
        "s02_unet_down_up: a two-level U-Net with concatenating skips; shapes printed",
        "s03_no_skip: remove the skips: low-noise denoising fails (loss by t)",
        "s04_time: time embedding added per block, against concatenated as an input channel",
        "s05_film: FiLM conditioning (scale and shift per channel)",
        "s06_patches: patchify and unpatchify; a round trip test",
        "s07_dit: a DiT with adaLN; train on Fashion-MNIST latents or pixels (cached)",
        "s08_zero: adaLN-Zero against random initialisation of the modulation: loss curves",
        "s09_patch_size: patch 2 against 4: tokens, FLOPs, quality",
        "s10_equal_compute: U-Net against DiT at equal training FLOPs: classifier agreement and Frechet distance",
        "s11_attention_where: self-attention at the lowest U-Net level only, against none",
        "s12_lab: lab.denoisers.UNet and DiT as they stand"],
       ["wrong: a U-Net without skips: high-noise steps fine, fine detail never restored",
        "nolearn (slow): modulation initialised at random instead of zero: the transformer lags",
        "crashes: unpatchify with the wrong channel order (or a silent shuffle caught by the round-trip test)"],
       "A backbone at equal compute: from FLOPs per step, loss by t and sample quality of both backbones at two sizes, "
       "to the named result, the compute at which the transformer would match the U-Net on this data, by extrapolation "
       "stated as such. Interview angles: why U-Nets for diffusion; what adaLN-Zero does; patches vs convolutions.",
       ["Ronneberger, Fischer and Brox, 2015, U-Net: Convolutional Networks for Biomedical Image Segmentation "
        "(arXiv:1505.04597)",
        "Peebles and Xie, 2023, Scalable Diffusion Models with Transformers (arXiv:2212.09748)",
        "Perez et al., 2018, FiLM (arXiv:1709.07871)",
        "Dhariwal and Nichol, 2021, Diffusion models beat GANs on image synthesis (arXiv:2105.05233): U-Net ablations",
        "Dosovitskiy et al., 2020, An image is worth 16x16 words (arXiv:2010.11929): patches, in prose (Book 13 ch. 20 "
        "owns the vision transformer)"],
       papers=["Ronneberger, Fischer and Brox, 2015, U-Net: Convolutional Networks for Biomedical Image Segmentation",
               "Peebles and Xie, 2023, Scalable Diffusion Models with Transformers"],
       figures=["schematic: the U-Net with shapes and skips",
                "schematic: a DiT block with adaLN-Zero",
                "chart: loss by t with and without skips",
                "chart: quality against training FLOPs, U-Net against DiT"],
       lab=["lab/denoisers.py UNet, DiT, DiTBlock, patchify (stint), taught as they stand"],
       data=FASHION),

    ch(21, "text-conditioning-and-guidance", "Text Conditioning and Guidance", "lesson", 16,
       "Train a model on captioned scenes and ask for \"a red disc above a blue square\": it draws a red disc and a "
       "blue square, placed anywhere, one time in three. Mix the conditional and unconditional predictions with a "
       "guidance scale of 3 and a program that checks captions passes far more samples. At a scale of 10 the colours "
       "saturate and the shapes repeat.",
       ["Conditional generation", "Text encoders", "Cross-attention in the denoiser", "Classifier guidance",
        "Classifier-free guidance", "The guidance scale", "Artefacts of strong guidance", "Thresholding"],
       ["conditional generative model", "text encoder", "classifier guidance", "classifier-free guidance",
        "guidance scale", "conditioning dropout", "null condition", "dynamic thresholding"],
       ["cross-attention, attention, query, key, value, padding mask (B3 ch. 19)", "tokeniser (B5 ch. 3)",
        "transformer (B3 ch. 20)", "score (of a density), Bayes' rule (ch. 10; B1 ch. 19)", "U-Net, diffusion "
        "transformer (ch. 20)", "CLIP and joint embeddings (B13 ch. 21, forward pointer; not used: no pretrained weights)",
        "lab.scenes (stint)"],
       ["s01_scenes: lab.scenes: captions, images and the caption checker that scores a sample",
        "s02_class_cond: class-conditional diffusion on Fashion-MNIST by a label embedding: classifier agreement",
        "s03_text_encoder: a tiny transformer text encoder over the caption vocabulary, trained jointly",
        "s04_cross_attention: cross-attention from U-Net features to caption tokens",
        "s05_train: text-conditional model on scenes (cached): caption pass rate at guidance 1",
        "s06_cg: classifier guidance with a noisy-image classifier trained here: the gradient added to the score",
        "s07_dropout: conditioning dropout at 10 %: one network, conditional and unconditional",
        "s08_cfg: classifier-free guidance: pass rate and diversity against the scale 0 to 10",
        "s09_artefacts: at high scale: pixel saturation measured, diversity collapse measured",
        "s10_threshold: dynamic thresholding of the predicted x_0: saturation cut at the same scale",
        "s11_no_dropout: guidance on a model trained without dropout: the unconditional branch is undefined (wrong)",
        "s12_relations: which caption parts fail: colour, shape, position, count, by guidance scale"],
       ["wrong: classifier-free guidance on a model never trained unconditionally",
        "wrong: high guidance scale: caption pass rate up, diversity and pixel range collapsed",
        "wrong: a caption checker that reads only colour passes position errors (the checker's own mutant)"],
       "The guidance trade: from caption pass rate, diversity and saturation against the scale, with and without "
       "thresholding, to the named result, the scale that maximises pass rate at a stated diversity floor. Interview "
       "angles: derive classifier-free guidance from Bayes' rule; why dropout; what high guidance breaks; text encoder "
       "choices.",
       ["Ho and Salimans, 2022, Classifier-Free Diffusion Guidance (arXiv:2207.12598)",
        "Saharia et al., 2022, Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding (Imagen, "
        "arXiv:2205.11487): text encoder scale, dynamic thresholding",
        "Dhariwal and Nichol, 2021 (arXiv:2105.05233): classifier guidance",
        "Nichol et al., 2021, GLIDE (arXiv:2112.10741), in prose",
        "dated: text encoders used by public text-to-image models, from their reports; not reproduced"],
       papers=["Ho and Salimans, 2022, Classifier-Free Diffusion Guidance",
               "Saharia et al., 2022, Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding"],
       figures=["schematic: text encoder, cross-attention and the guided combination",
                "chart: caption pass rate and diversity against guidance scale",
                "image grid: one caption at scales 0, 1, 3 and 10, with and without thresholding",
                "chart: failures by caption part"],
       lab=["lab/scenes.py (stint): make_scenes, encode_captions, check_caption", "lab/diffusion.py guided (stint)",
            "lab/denoisers.py context conditioning (stint)"],
       data=SCENES + "; " + FASHION),

    ch(22, "control-and-adaptation", "Control and Adaptation", "lesson", 15,
       "The scene model draws what the caption says, but not where you want it. Feed it a layout map through a copy of "
       "its encoder whose output layers start at zero, and it obeys the map from the first step without forgetting how "
       "to draw. Teach it a new colour with a few images and a low-rank adapter, and without care it paints everything "
       "in that colour.",
       ["Spatial control", "A trainable copy", "Zero convolutions", "Control strength", "Adapting to new concepts",
        "LoRA on a denoiser", "Forgetting and prior preservation"],
       ["ControlNet", "zero convolution", "control signal", "subject-driven fine-tuning", "prior-preservation loss",
        "language drift"],
       ["low-rank adaptation, LoRA, adapter, adapter merging (B9 ch. 3)", "catastrophic forgetting (B9 ch. 28)",
        "fine-tuning, freezing (B3 ch. 21)", "U-Net, feature-wise linear modulation (ch. 20)", "classifier-free guidance "
        "(ch. 21)", "lab.lora.LoRALinear (B9, frozen; applied to the denoiser's linear maps)"],
       ["s01_layout: layout maps from lab.scenes: where each object should be",
        "s02_naive: concatenate the map as input channels and fine-tune everything: obeys maps, forgets captions",
        "s03_copy: a trainable copy of the encoder half, the original frozen",
        "s04_zero_conv: zero-initialised 1x1 convolutions join them: output unchanged at step 0 (tested)",
        "s05_train: train on layouts: map agreement (IoU of object masks) and caption pass rate",
        "s06_random_init: the same with random-initialised joins: early steps destroy the base model's samples",
        "s07_strength: scale the control residuals 0 to 1.5",
        "s08_new_colour: five images of a new colour (\"teal\"); LoRA on the denoiser's attention and projection layers",
        "s09_drift: after adaptation, every colour drifts towards teal: language drift, measured by the caption checker",
        "s10_prior: prior-preservation loss with the model's own samples of other colours",
        "s11_merge: merge the adapter; switch it off; the base model unchanged (tested)"],
       ["wrong: a control branch with random-initialised joins damages the base model at step 0",
        "wrong: LoRA adaptation with no prior preservation: the new concept leaks into every caption",
        "crashes or wrong: a layout map at the wrong resolution for the copied encoder (what prints decides)"],
       "Control without forgetting: from map agreement, caption pass rate and drift with and without each safeguard, to "
       "the named result, the adapter rank and prior weight that teach the new colour at a stated drift. Interview "
       "angles: why zero convolutions; ControlNet vs fine-tuning; LoRA for images; language drift.",
       ["Zhang, Rao and Agrawala, 2023, Adding Conditional Control to Text-to-Image Diffusion Models (arXiv:2302.05543)",
        "Ruiz et al., 2022, DreamBooth (arXiv:2208.12242): prior-preservation loss, language drift",
        "Hu et al., 2021, LoRA (arXiv:2106.09685; Book 9 ch. 3's paper file, recalled)",
        "Gal et al., 2022, Textual inversion (arXiv:2208.01618), in prose",
        "Mou et al., 2023, T2I-Adapter (arXiv:2302.08453), in prose"],
       papers=["Zhang, Rao and Agrawala, 2023, Adding Conditional Control to Text-to-Image Diffusion Models",
               "Ruiz et al., 2022, DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation"],
       figures=["schematic: the frozen denoiser, its trainable copy and the zero convolutions",
                "chart: map agreement and caption pass rate over training, zero against random joins",
                "image grid: control strength sweep on one layout",
                "chart: colour drift with and without prior preservation"],
       lab=["lab/lora.py (B9, frozen) on lab.denoisers' linear layers", "lab/scenes.py layout maps (stint)"],
       data=SCENES),

    ch(23, "editing-and-inpainting", "Editing and Inpainting", "lesson", 15,
       "Noise a scene halfway, then denoise it under a new caption: the disc turns square, and everything else drifts "
       "too. Noise it a little and nothing changes; noise it fully and you get a new scene. Inpaint a hole by pasting "
       "the known pixels at every step, and the seam shows; resample a few times per step and it heals.",
       ["Editing by partial noising", "The strength trade-off", "Inverting a sample", "Inpainting by replacement",
        "Harmonising the seam", "Editing with masks", "What editing cannot keep"],
       ["SDEdit", "noise strength (of an edit)", "inpainting", "DDIM inversion", "resampling (in inpainting)"],
       ["DDIM, deterministic sampler (ch. 14)", "classifier-free guidance, guidance scale (ch. 21)", "forward process "
        "(ch. 12)", "lab.scenes (stint: the renderer gives the exact edited target)"],
       ["s01_partial: noise a scene to t, denoise under the same caption: distance to the original by t",
        "s02_sdedit: denoise under an edited caption (colour change): caption pass rate and change outside the object",
        "s03_strength: the strength sweep: edit success against faithfulness, with the renderer's exact target",
        "s04_invert: DDIM inversion of a sample, then reconstruction: error by step count",
        "s05_invert_cfg: inversion with guidance above 1: reconstruction fails (wrong)",
        "s06_replace: inpaint a hole by replacing known pixels with their noised versions at each step",
        "s07_seam: the seam measured: gradient magnitude at the mask border",
        "s08_resample: RePaint-style resampling: r = 1, 5, 10 per step: seam and cost",
        "s09_masked_edit: edit only inside a mask: change outside the mask exactly zero",
        "s10_cannot: object identity across an edit: what the renderer says should stay, and how much does"],
       ["wrong: DDIM inversion under strong guidance: the inverted noise does not reconstruct the image",
        "wrong: inpainting by replacement alone: a visible seam",
        "wrong: an edit judged by caption pass rate alone: the rest of the scene changed (faithfulness measured)"],
       "The editing budget: from edit success, change outside the edited object and network calls across strength and "
       "resampling, to the named result, the strength and resampling count that a stated faithfulness allows. "
       "Interview angles: SDEdit's trade-off; why DDIM inversion fails with guidance; inpainting seams.",
       ["Meng et al., 2021, SDEdit (arXiv:2108.01073)",
        "Lugmayr et al., 2022, RePaint (arXiv:2201.09865)",
        "Mokady et al., 2022, Null-text inversion (arXiv:2211.09794): inversion under guidance, in prose",
        "Hertz et al., 2022, Prompt-to-prompt (arXiv:2208.01626), in prose"],
       papers=["Meng et al., 2021, SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations"],
       figures=["image grid: one edit at five strengths",
                "chart: edit success against faithfulness over strength",
                "image grid: inpainting with r = 1, 5, 10",
                "chart: inversion error by guidance scale"],
       data=SCENES),

    ch(24, "measuring-image-models", "Measuring Image Models", "lesson", 15,
       "Compute FID with 500 samples and two models are ten points apart; with 10,000 they are one point apart, in the "
       "other order. The number depends on the sample count, on the features, and on the images the features were "
       "trained on. A model that copies its training set scores best of all.",
       ["What a metric for samples must see", "The Frechet distance in feature space", "Sample-size bias",
        "Features decide", "Precision and recall", "Kernel distances", "Copies", "Human judgement and its cost"],
       ["Frechet inception distance", "feature extractor (of a metric)", "Inception score", "kernel inception distance", "precision (of a generative "
        "model)", "recall (of a generative model)", "two-alternative forced choice"],
       ["Gaussian distribution, covariance matrix (B1 ch. 18)", "matrix square root via the SVD or eigenvalues "
        "(B1 ch. 6-7)", "k-nearest neighbours (B2 ch. 11)", "copy check, mode coverage (ch. 1)", "bias, estimator, "
        "bootstrap (B1 ch. 21)", "statistical power, paired test (B11 ch. 2)", "precision, recall (B2 ch. 9: the "
        "classification sense; this chapter qualifies them)", "memorisation (B3 ch. 27)", "rater guideline, inter-rater "
        "agreement (B9 ch. 12)", "lab.genmetrics (stint), lab.genzoo (ch. 6)"],
       ["s01_two_models: two cached models (ch. 18's and ch. 19's), FID on our classifier's features at 500 samples",
        "s02_frechet: the Frechet distance between Gaussians written by hand; check on known Gaussians",
        "s03_bias: FID against sample count 250 to 10,000, two models: the bias, and the order flipping",
        "s04_extrapolate: Chong and Forsyth's fit in 1/N: the extrapolated value",
        "s05_features: the same comparison on three feature extractors (classifier at two depths, a random network): "
        "rankings by extractor",
        "s06_copies: a model that returns training images: FID best of all; the copy check flags it",
        "s07_pr: precision and recall by k-nearest-neighbour manifolds: the truncation sweep of ch. 8 or guidance "
        "sweep of ch. 21 as a curve",
        "s08_kid: KID's unbiased estimate against FID's bias at small N",
        "s09_is: the Inception score on our classifier: high for a model that draws one perfect item per class",
        "s10_2afc: a two-alternative forced choice with a seeded STAND-IN rater program: trials needed for a stated "
        "difference (power, B11 ch. 2)",
        "s11_report: a measurement card: metric, features, N, bias correction, copies, interval"],
       ["wrong: comparing FIDs computed with different sample counts",
        "wrong: a copying model scores the best FID",
        "wrong: a one-item-per-class model scores a high Inception score"],
       "A measurement you can defend: from FID against N for two models, three feature extractors, precision and recall, "
       "KID and the 2AFC power calculation, to the named result, the samples and trials needed to separate two models "
       "that differ by a stated amount. Interview angles: what FID assumes; sample-size bias; precision vs recall; why "
       "human tests still matter and what they cost.",
       ["Heusel et al., 2017, GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium "
        "(arXiv:1706.08500): FID",
        "Salimans et al., 2016 (arXiv:1606.03498): Inception score",
        "Binkowski et al., 2018, Demystifying MMD GANs (arXiv:1801.01401): KID",
        "Kynkaanniemi et al., 2019, Improved precision and recall metric (arXiv:1904.06991)",
        "Sajjadi et al., 2018, Assessing generative models via precision and recall (arXiv:1806.00035), in prose",
        "Chong and Forsyth, 2020, Effectively unbiased FID and Inception score (arXiv:1911.07023)",
        "Kynkaanniemi et al., 2022, The role of ImageNet classes in FID (arXiv:2203.06026)",
        "Stein et al., 2023, Exposing flaws of generative model evaluation metrics (arXiv:2306.04675): human vs metrics",
        "Parmar, Zhang and Zhu, 2022, On aliased resizing and surprising subtleties in GAN evaluation (arXiv:2104.11222)",
        "dated: how public image-model reports measure quality (FID, human preference arenas); not reproduced"],
       papers=["Heusel et al., 2017, GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium"],
       figures=["chart: FID against sample count for two models (crossing), with the 1/N fit",
                "chart: model rankings under three feature extractors",
                "chart: precision against recall along a truncation or guidance sweep",
                "chart: 2AFC power against trials"],
       lab=["lab/genmetrics.py (stint) taught as it stands", "lab/genzoo.py feature extractors"],
       data=FASHION + "; " + SCENES),

    ch(25, "training-image-models-at-scale", "Training Image Models at Scale", "lesson", 15,
       "The raw weights at the end of a diffusion run draw worse samples than an average of the last few thousand "
       "steps' weights, by a margin no learning-rate change matches. Train at 16x16 first and then at 28x28, and the "
       "same compute buys better samples. Duplicate a hundred training images ten times, and the model starts to "
       "return them.",
       ["What changes with scale", "Averaging weights", "Resolution stages", "Data: captions, filters, duplicates",
        "Memorisation in image models", "Distributed and reproducible runs", "What a GPU changes"],
       ["EMA model", "EMA half-life", "resolution stage", "recaptioning", "data duplication rate"],
       ["exponential moving average (B3 ch. 11)", "near duplicate, deduplication (B6 ch. 5)", "memorisation (B3 ch. 27)",
        "extractable sequence, membership inference (B18 ch. 11, recalled for images)", "fair use, substantial "
        "similarity (B19 ch. 14)", "checkpoint, fingerprint, reproducible run (B6 ch. 13)", "data parallelism "
        "(B8 ch. 3; lab.ddp B8 ch. 7)", "synthetic data (B6)", "mixed precision, bfloat16, GPU (Book 7 ch. 3 and 6, "
        "reserved: recalled in a sentence)", "copy check (ch. 1)", "lab.gentrain EMA (stint)"],
       ["s01_ema: one cached run, sampled from raw weights and from EMAs of three half-lives",
        "s02_ema_bug: an EMA updated before the optimiser step or with the decay inverted: no gain (wrong)",
        "s03_stages: 16x16 then 28x28 against 28x28 throughout, at equal compute (cached)",
        "s04_recaption: scenes with partly wrong captions against recaptioned ones (captions from the renderer): pass "
        "rate",
        "s05_duplicates: plant 100 images duplicated 10 times; train; the copy check finds which come back",
        "s06_dedup: deduplicate by a perceptual hash, retrain: copies gone",
        "s07_ddp: the same training step on two CPU processes with lab.ddp: fingerprints agree with one process at the "
        "same global batch",
        "s08_checkpoint: save and resume with the EMA state (lab.checkpoint): the restart test, including the mutant that "
        "forgets the EMA",
        "s09_budget: FLOPs of each run, and the GPU-tier estimate for 64x64 (no GPU run here)"],
       ["wrong: an EMA whose decay is inverted or updated at the wrong moment: no gain, no error",
        "wrong: a resume that restores the weights but not the EMA: samples jump after restart",
        "wrong: duplicated training images returned nearly verbatim (memorisation measured)"],
       "Where the compute goes: from sample quality of raw and averaged weights, staged and unstaged training at equal "
       "FLOPs and copy rates against duplication, to the named result, the duplication count at which this model starts "
       "returning its training images. Interview angles: why weight averaging helps diffusion; progressive resolution; "
       "memorisation and deduplication; what to checkpoint.",
       ["Karras et al., 2024, Analyzing and improving the training dynamics of diffusion models (EDM2, "
        "arXiv:2312.02696): post-hoc EMA",
        "Carlini et al., 2023, Extracting training data from diffusion models (arXiv:2301.13188)",
        "Somepalli et al., 2022, Diffusion art or digital forgery? (arXiv:2212.03860)",
        "Betker et al., 2023, Improving image generation with better captions (DALL-E 3 report): recaptioning",
        "Schuhmann et al., 2022, LAION-5B (arXiv:2210.08402): dataset construction facts (not downloaded)",
        "Podell et al., 2023, SDXL (arXiv:2307.01952): multi-stage, aspect-ratio and resolution conditioning",
        "dated: dataset sizes and filtering steps public image models report; not reproduced"],
       figures=["chart: sample quality against EMA half-life",
                "chart: quality against compute, staged against unstaged",
                "chart: copy distance of planted duplicates against duplication count"],
       lab=["lab/gentrain.py EMA (stint)", "lab/ddp.py, lab/checkpoint.py (B8, B6, frozen)"],
       data=FASHION + "; " + SCENES),

    ch(26, "project-a-small-text-conditional-model", "Project: A Small Text-Conditional Model", "project", 20,
       "Build a text-to-image model end to end: a first-stage autoencoder, a text encoder, a denoiser with "
       "cross-attention, classifier-free guidance, a fast sampler and a measurement card, on captioned scenes small "
       "enough for one laptop thread. It passes most captions about colour and shape, half about position, and almost "
       "none about counting three objects. The GPU-tier version is described and costed, not run.",
       ["The goal and the acceptance test", "Stage 1: data and the caption checker", "Stage 2: the first stage",
        "Stage 3: the text encoder", "Stage 4: the denoiser", "Stage 5: guidance and sampling",
        "Stage 6: the measurement card", "Stage 7: the failures", "The GPU tier", "What this model cannot do"],
       [],
       ["latent diffusion model, latent scale factor (ch. 19)", "U-Net, diffusion transformer (ch. 20)",
        "text encoder, classifier-free guidance, guidance scale, conditioning dropout (ch. 21)", "DDIM (ch. 14)",
        "Frechet inception distance, precision, recall (ch. 24)", "EMA model (ch. 25)", "copy check (ch. 1)",
        "terminal signal-to-noise ratio (ch. 18)", "model card (B6 ch. 17)"],
       ["s01_acceptance: the test first: caption pass rate by caption part, Frechet distance on our scene classifier's "
        "features, copy check, and the schedule's terminal SNR",
        "s02_data: 50,000 scenes with captions from lab.scenes; train, validation and held-out caption combinations",
        "s03_first_stage: a ConvVAE on scenes at 32x32 (cached)",
        "s04_text: the text encoder and its tokeniser over the caption grammar",
        "s05_denoiser: a latent U-Net with cross-attention",
        "s06_train: the long run, cached, with EMA (stated in print: minutes or hours on one thread)",
        "s07_guidance: the guidance sweep on validation captions",
        "s08_sampler: DDIM steps against pass rate",
        "s09_card: the measurement card filled in",
        "s10_held_out: captions whose combinations never appeared in training (a red triangle, if red triangles were "
        "held out): compositional generalisation, measured",
        "s11_failures: counting, relations and small objects: failure counts",
        "s12_gpu_tier: the GPU-tier configuration at 64x64, its FLOPs by count and the run it would take; not run"],
       ["wrong: an acceptance test on random validation captions hides that held-out combinations fail",
        "wrong: a caption checker with a planted blind spot (it ignores counts) passes a model that cannot count "
        "(the mutant)"],
       "What the small model knows: from pass rates by caption part on seen and held-out combinations, the measurement "
       "card and the GPU-tier estimate, to the named result, the caption parts this model has learned and the compute "
       "the next tier would need, as an estimate stated as such. Interview angles: design a text-to-image model under a "
       "compute budget; measure compositional generalisation; what to log in a measurement card.",
       ["dated: the published architecture of one or two public text-to-image systems (first stage, text encoder, "
        "backbone), from their reports, as a comparison of scale; not reproduced",
        "Hessel et al., 2021, CLIPScore (arXiv:2104.08718): the caption-agreement metric our checker stands in for, in "
        "prose",
        "Ghosh, Hajishirzi and Schmidt, 2023, GenEval (arXiv:2310.11513): object-focused checks of composition"],
       figures=["schematic: the whole system with tensor shapes",
                "chart: caption pass rate by caption part, seen against held-out combinations",
                "image grid: samples for twelve captions",
                "chart: pass rate against guidance scale and DDIM steps"],
       lab=["lab/scenes.py, lab/vae.py, lab/denoisers.py, lab/diffusion.py, lab/gentrain.py (stint)",
            "lab/genzoo.py scenes_classifier"],
       data=SCENES),
]

PARTS = [("part.gi.likelihood", PART_LIKELIHOOD), ("part.gi.adversaries", PART_ADVERSARIES),
         ("part.gi.diffusion", PART_DIFFUSION), ("part.gi.systems", PART_SYSTEMS)]
