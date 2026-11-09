# Books 12–15 — Generative Models, Vision, Robotics, Science, Production ML

Pages are all-in (chapter + its share of solutions). Each book adds ~20 pages of front and back matter. Bracketed numbers are planned paper files. Each part closes with a project chapter. A project marked GPU tier needs a rented GPU for its reference run and has a small CPU version.

---

## One Artificial Intelligence Book 12 — Generative Models I: Foundations and Images (~426 pp)

**Part I — Models with a likelihood**

1. **What generative modelling is** (15 pp) — Learning a distribution, sampling from it, and the methods' map, on 2D points.
2. **Autoregressive image models** (15 pp) — Pixel by pixel, masked convolutions. [2]
3. **Variational autoencoders** (18 pp) — The ELBO recalled from Book 2, reparameterisation, posterior collapse staged. [1]
4. **VQ-VAE** (15 pp) — Discrete latents, codebooks, codebook collapse. [1]
5. **Normalising flows** (16 pp) — Invertible maps, change of variables, why flows are exact and limited. [2]
6. **Project: a VAE on small images** (20 pp) — Train, inspect latent space, trade reconstruction against sampling.

**Part II — Adversaries and energies**

7. **Generative adversarial networks** (16 pp) — The minimax game, on 2D points first. [1]
8. **Stabilising GANs** (16 pp) — Wasserstein loss, gradient penalties, style-based generators. [3]
9. **Energy-based models** (15 pp) — Unnormalised densities, MCMC training. [1]
10. **Score matching** (16 pp) — Learning the gradient of the log-density, noise levels. [2]
11. **Project: cause and cure mode collapse** (20 pp) — Make a GAN collapse on purpose, then test each fix.

**Part III — Diffusion and flow matching**

12. **Denoising diffusion** (18 pp) — The forward and reverse processes, trained on 2D points where you can see each step. [1]
13. **The SDE view** (16 pp) — Stochastic differential equations and Fokker–Planck, taught from simulation. [1]
14. **Samplers** (16 pp) — DDIM, probability-flow ODEs, step count against quality. [2]
15. **Flow matching** (16 pp) — Probability paths, conditional flow matching, a simpler training objective. [1]
16. **Straighter and faster paths** (15 pp) — Rectified flow and consistency models. [2]
17. **Discrete diffusion** (15 pp) — Generating text and other discrete data. [1]
18. **Project: from points to small images** (20 pp) — One diffusion codebase scaled from 2D to small images, with a planted noise-schedule bug.

**Part IV — Image systems**

19. **Latent diffusion** (16 pp) — Diffusing in a compressed space, the VAE's role. [1]
20. **U-Nets and diffusion transformers** (16 pp) — The two backbones, patches, conditioning layers. [2]
21. **Text conditioning and guidance** (16 pp) — Text encoders, cross-attention, classifier-free guidance and its artefacts. [2]
22. **Control and adaptation** (15 pp) — ControlNet and LoRA for images. [2]
23. **Editing and inpainting** (15 pp) — Editing by partial noising and masking. [1]
24. **Measuring image models** (15 pp) — FID computed too cheaply, what it misses, perceptual and human tests. [1]
25. **Training image models at scale** (15 pp) — Datasets, EMA, resolution stages, using the tools of Books 6–8.
26. **Project: a small text-conditional model** (20 pp) — Conditioned generation on simple captioned images. GPU tier.

---

## One Artificial Intelligence Book 13 — Generative Models II: Video, Audio and Multimodal (~446 pp)

Audio examples are delivered by URL or QR code in print and embedded in the HTML reader. Video is reproduced only at toy scale, on synthetic moving shapes.

**Part I — Video**

1. **Video as data** (15 pp) — Frames, compression, motion; why video is more than many images.
2. **Temporal attention** (15 pp) — Extending image models across time. [1]
3. **Spacetime patches** (16 pp) — Video transformers and video latents. [2]
4. **Consistency over time** (15 pp) — Flicker, object permanence, long clips. [1]
5. **Measuring video models** (15 pp) — Metrics, their failures, human judgement.
6. **Project: tiny clips of moving shapes** (20 pp) — A small video diffusion model on synthetic data.

**Part II — Audio foundations**

7. **Sound as data** (15 pp) — Sampling, aliasing, loudness; hear each one.
8. **Spectrograms and the mel scale** (15 pp) — Time against frequency, what perception compresses.
9. **Phase** (15 pp) — Throw away phase and hear the voice turn robotic; Griffin–Lim and its limit. [1]
10. **Neural vocoders** (16 pp) — WaveNet to GAN vocoders. [3]
11. **Project: a small vocoder** (20 pp) — Spectrogram back to sound on a licensed single-speaker dataset. GPU tier.

**Part III — Speech and music**

12. **Speech recognition with CTC** (16 pp) — Alignment-free training, decoding. [1]
13. **Transformer speech recognition** (15 pp) — Encoder-decoder models, robustness, timestamps. [2]
14. **Text-to-speech: Tacotron and FastSpeech** (16 pp) — Attention-based and duration-based acoustic models. [2]
15. **Text-to-speech: VITS and diffusion** (16 pp) — End-to-end and diffusion approaches. [2]
16. **Voice conversion** (15 pp) — Separating content and speaker, on consented or openly licensed voices only. [1]
17. **Real-time voice** (15 pp) — Latency budgets, interruption, full-duplex conversation. [1]
18. **Music generation** (15 pp) — Symbolic and audio approaches, conditioning; public-domain or original training material. [2]
19. **Project: a small text-to-speech model** (20 pp) — A small acoustic model plus your vocoder on a licensed dataset. GPU tier.

**Part IV — Multimodal models**

20. **Vision transformers** (15 pp) — Images as patches, data hunger, what they share with text models. [1]
21. **CLIP and joint embeddings** (15 pp) — Matching text and images, zero-shot use. [1]
22. **Vision inside language models** (16 pp) — Image tokens, fusion, training data. [2]
23. **Audio inside language models** (15 pp) — Audio as input and output in one model. [1]
24. **Multimodal post-training** (15 pp) — Preferences and evals across media.
25. **One model for all media** (15 pp) — Shared backbones against pipelines of specialised models.
26. **Watermarking and provenance** (15 pp) — Embedding signals, provenance metadata, removal attacks. [1]
27. **Consent and synthetic-media detection** (15 pp) — Voice-cloning consent, detectors and why they age.
28. **Project: a tiny vision-language model** (20 pp) — Answer questions about simple generated images with the running project.

---

## One Artificial Intelligence Book 14 — Vision, Robotics and Science (~478 pp)

The first book to cut if the series has to shrink: it has the weakest evidence from postings and strong evidence from courses and research.

**Part I — Computer vision**

1. **Cameras and image formation** (15 pp) — Pinhole model, intrinsics, distortion, by simulating a camera.
2. **Object detection** (16 pp) — Anchors, one-stage and two-stage models, transformers for detection. [3]
3. **Segmentation** (16 pp) — Semantic, instance, and prompted segmentation. [2]
4. **Tracking and video understanding** (15 pp) — Following objects, action recognition. [1]
5. **Explaining vision models** (15 pp) — Saliency, and tests that show many saliency maps do not explain the model. [1]
6. **Project: a small detector** (20 pp) — Train on synthetic scenes, and find its failures by slice.

**Part II — 3D vision**

7. **Multi-view geometry** (15 pp) — Epipolar constraints, triangulation, structure from motion.
8. **Depth and point clouds** (15 pp) — Monocular depth, point networks. [1]
9. **Neural radiance fields** (16 pp) — Volume rendering, positional encoding. [1]
10. **Gaussian splatting** (15 pp) — Explicit 3D primitives, fast rendering. [1]
11. **Project: a NeRF of a small scene** (20 pp) — A small scene on a laptop, plus a GPU-tier full version.

**Part III — Robotics**

12. **Robot kinematics and dynamics** (15 pp) — Joints, frames, forward and inverse kinematics in a simulator.
13. **Classical control** (15 pp) — PID and LQR on simulated systems.
14. **Model predictive control** (15 pp) — Planning by optimisation at every step.
15. **State estimation** (15 pp) — Kalman filters, particle filters, sensor fusion.
16. **Simulators** (15 pp) — Contact, physics fidelity and what simulators get wrong.
17. **Visuomotor and diffusion policies** (16 pp) — From pixels to actions; action diffusion. [2]
18. **Sim-to-real** (15 pp) — Domain randomisation and the reality gap, on simulator pairs. [2]
19. **Vision-language-action models** (15 pp) — Foundation models for robots; recalling Book 13. [2]
20. **World models** (16 pp) — Learning to predict the world in latent space and planning inside it. [2]
21. **Project: a simulated arm** (20 pp) — Solve a manipulation task with control and with imitation, and compare.

**Part IV — Graphs and science**

22. **Graph neural networks** (16 pp) — Message passing, over-smoothing, scaling on graphs. [2]
23. **Geometric and equivariant networks** (16 pp) — Building symmetry into the model. [1]
24. **Protein structure** (16 pp) — The problem, attention over residues, what confidence scores mean. [2]
25. **Molecules and materials** (15 pp) — Property prediction, generation, benign public datasets. [2]
26. **Weather and neural simulators** (15 pp) — Learned forecasting and neural operators against numerical models. [2]
27. **Health and medical data** (15 pp) — Evidence standards, distribution shift, why retrospective scores mislead. [1]
28. **Models as scientific tools** (15 pp) — Literature, hypotheses and lab loops; what has been publicly measured. [1]
29. **Time-dependent science data** (15 pp) — Irregular sampling and physical constraints in scientific measurement.
30. **Project: a graph network for molecules** (20 pp) — Predict a property on a public benign dataset, against a non-graph baseline.

---

## One Artificial Intelligence Book 15 — Production ML and Recommendation (~448 pp)

**Part I — The system around the model**

1. **What changes in production** (15 pp) — Data shifts, latency, and how a good notebook turns into a bad service.
2. **Data and features** (15 pp) — Pipelines, feature stores, point-in-time correctness.
3. **Training-serving skew** (15 pp) — Two code paths, one feature, a silent gap staged and found.
4. **Labels and data quality** (15 pp) — Delayed labels, noisy labels, data validation. [1]
5. **Deploying models** (15 pp) — Shadow, canary, rollback, model registries.
6. **Project: an end-to-end ML service** (20 pp) — Pipeline, training, serving and tests for a small prediction task.

**Part II — Keeping it working**

7. **Distribution shift** (15 pp) — Covariate, label and concept shift; detecting each. [1]
8. **Monitoring** (15 pp) — What to watch when labels arrive late, alerts people keep trusting.
9. **Continual learning** (16 pp) — Retraining cadence, online learning, catastrophic forgetting. [2]
10. **Debugging production failures** (15 pp) — Case-style faults; finding whether the data, code or world changed. [1]
11. **ML platforms** (15 pp) — What a platform team builds and when you need one.
12. **Fairness and governance** (15 pp) — Metrics that cannot all be satisfied, audits, documentation. [2]
13. **Project: inject drift and catch it** (20 pp) — Attack your own service with shifts and bugs, then measure detection delay.

**Part III — Recommendation, search and ads**

14. **Collaborative filtering** (15 pp) — Matrix factorisation, implicit feedback, cold starts. [1]
15. **Two-tower retrieval** (16 pp) — Candidate generation at scale, sampling bias. [1]
16. **Ranking** (16 pp) — Learning to rank, multi-objective rankers, position bias. [2]
17. **Sequence models for recommendation** (15 pp) — User histories with transformers. [1]
18. **Search relevance** (15 pp) — Query understanding, BM25, hybrid retrieval, relevance metrics. [1]
19. **Ads and auctions** (15 pp) — Click prediction, calibration, auctions and their incentives. [1]
20. **Feedback loops and exploration** (15 pp) — How recommenders shape their own data, simulated and corrected. [1]
21. **Project: a recommender** (20 pp) — Two-tower retrieval and a ranker on an open dataset, evaluated offline and in simulation.

**Part IV — Experiments, forecasting and design**

22. **A/B tests** (16 pp) — Power, peeking, sample-ratio mismatch, each staged with a simulator. [1]
23. **Causal inference** (16 pp) — Confounding, difference-in-differences, instruments, when no experiment is possible. [1]
24. **Classical forecasting** (15 pp) — Baselines that are hard to beat, backtesting properly.
25. **Deep forecasting** (15 pp) — Global models, demand and capacity forecasting.
26. **Data science on an AI product** (15 pp) — Growth, usage and quality metrics, with experiments on model changes.
27. **ML system design** (18 pp) — A repeatable method: requirements, data, model, serving, monitoring, cost; worked three times.
28. **Project: a full system design** (20 pp) — Design, build a small version and A/B-test it in simulation.
