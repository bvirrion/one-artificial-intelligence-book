# Books 1–4 — Foundations

Pages are all-in (chapter + its share of solutions). Each book adds ~20 pages of front and back matter. Bracketed numbers are planned paper files. Each part closes with a project chapter.

---

## One Artificial Intelligence Book 1 — Mathematics for AI (~450 pp)

The reader starts from high-school maths. Every result is first seen running in code, then stated. The One Math books carry the proofs this book skips.

**Part I — Vectors and matrices**

1. **Numbers on a computer** (15 pp) — Integers and floats in NumPy, rounding, overflow, and why a sum can depend on its order.
2. **Vectors** (15 pp) — Arrays as points and directions, dot products, norms, cosine similarity on small word vectors.
3. **Matrices as transformations** (16 pp) — Rotate, scale and shear a picture, then read the matrix that did it.
4. **Matrix multiplication and broadcasting** (15 pp) — Composition of maps, shapes, broadcasting rules and the shape bugs they hide.
5. **Linear systems and least squares** (16 pp) — Solving, rank, projections, and fitting a line as a projection.
6. **Eigenvalues and eigenvectors** (16 pp) — What repeated multiplication converges to, power iteration, symmetric matrices.
7. **The singular value decomposition** (16 pp) — Any matrix as rotate, scale, rotate; low-rank approximation; conditioning.
8. **Index notation and einsum** (15 pp) — Writing any tensor operation as one line, and reading other people's einsum and einops.
9. **Project: compress an image and rank a small web** (20 pp) — SVD compression measured against error, then PageRank by power iteration.

**Part II — Calculus for learning**

10. **Derivatives you can check** (15 pp) — Slopes, the rules, and verifying each one numerically with finite differences.
11. **Gradients** (15 pp) — Many inputs, one output, the rule that small changes in several inputs add, and the gradient as the direction of fastest change.
12. **The chain rule on graphs** (15 pp) — Composition as a computation graph, forward and backward accumulation by hand.
13. **Matrix calculus** (16 pp) — Derivatives with vector and matrix shapes, Jacobians, and the identities used in practice.
14. **Curvature** (15 pp) — Taylor expansions, Hessians, saddle points, and why curvature sets the step size.
15. **Project: fit a curve with hand-derived gradients** (20 pp) — Derive the gradient, gradient-check it, plant a sign bug, and watch it train anyway for a while.

**Part III — Probability and statistics**

16. **Probability by simulation** (15 pp) — Events, conditioning and independence, each checked by sampling first.
17. **Random variables and expectations** (16 pp) — Distributions, mean and variance, linearity, and the common families.
18. **Gaussians** (16 pp) — One and many dimensions, covariance as a shape, conditioning, and sampling them.
19. **Bayes' rule** (15 pp) — Priors and posteriors, base-rate traps, conjugate updating on coin flips.
20. **Limit theorems and Monte Carlo** (15 pp) — Law of large numbers, central limit theorem, estimating integrals by sampling, importance sampling.
21. **Estimation** (16 pp) — Maximum likelihood, MAP, confidence intervals, and the bootstrap.
22. **Project: a naive Bayes spam filter** (20 pp) — Build, evaluate and break it: log probabilities against underflow, smoothing against zero counts.

**Part IV — Information and optimisation**

23. **Entropy and cross-entropy** (15 pp) — Surprise, code length, and why classifiers minimise cross-entropy. [1]
24. **KL divergence and mutual information** (15 pp) — Distance between distributions, compression as modelling, measuring on real text.
25. **Gradient descent and conditioning** (16 pp) — Step sizes, ill-conditioned bowls, and the zig-zag you can see.
26. **Stochastic gradients** (15 pp) — Noise from minibatches, what it does to convergence, why it can help.
27. **Convexity and constraints** (16 pp) — Convex sets and functions, Lagrange multipliers, duality on a small problem.
28. **Project: fit a regression three ways** (20 pp) — Normal equations, SVD and SGD on the same data, compared on accuracy, time and failure.

---

## One Artificial Intelligence Book 2 — Classical AI and Machine Learning (~488 pp)

**Part I — Search and reasoning**

1. **State-space search** (15 pp) — BFS, DFS and A\* on a maze, with heuristics you can break. [1]
2. **Minimax and constraint solving** (15 pp) — Game trees, pruning, backtracking with propagation.
3. **Logic and planning** (15 pp) — Propositional reasoning, SAT, and classical planning as search. [1]
4. **Project: a puzzle-solving agent** (20 pp) — One agent solving sliding puzzles and Sudoku; compare what each method costs.

**Part II — Supervised learning**

5. **What learning is** (15 pp) — Train, validation and test; generalisation seen on a sine curve.
6. **Linear regression** (15 pp) — The model, its loss, and its probabilistic reading.
7. **Logistic regression and softmax** (15 pp) — Classification from scratch, decision boundaries, feature scaling.
8. **Regularisation and bias-variance** (16 pp) — Ridge, lasso, and the decomposition measured by resampling.
9. **Metrics and cross-validation** (16 pp) — Accuracy, precision, recall, ROC, class imbalance, and how to split honestly.
10. **Data leakage** (15 pp) — Target, temporal and group leakage staged one at a time; each gives a score that looks right and is wrong.
11. **Kernels and support vector machines** (16 pp) — Margins, the kernel trick, and nearest neighbours as a kernel cousin. [1]
12. **Project: an end-to-end tabular classifier** (20 pp) — From a public table to an honest test score, with a leakage audit.

**Part III — Trees and ensembles**

13. **Decision trees** (16 pp) — Gini, entropy and variance splits, pruning, watching a tree overfit.
14. **Bagging and random forests** (16 pp) — Why averaging lowers variance, feature subsampling, out-of-bag error, misleading importances. [1]
15. **AdaBoost and gradient boosting** (16 pp) — Reweighting, then boosting as gradient descent on a loss. [2]
16. **XGBoost** (16 pp) — Second-order objective, regularised leaf weights, split finding with sparse data. [1]
17. **LightGBM and CatBoost** (16 pp) — Histogram splits, GOSS and EFB; ordered boosting and categorical features without target leakage. [2]
18. **Project: boosting from scratch against XGBoost** (20 pp) — Build tree, forest and booster, compare with the library; tune, stop early, read SHAP, and see when a network loses on tabular data.

**Part IV — Unsupervised and probabilistic models**

19. **Clustering** (15 pp) — k-means and its failures, hierarchical methods, choosing k.
20. **PCA and dimensionality reduction** (15 pp) — PCA through the SVD, then t-SNE and UMAP and what their pictures do not show.
21. **Gaussian mixtures and EM** (16 pp) — Soft clustering, the EM algorithm, the ELBO met for the first time. [1]
22. **Graphical models** (16 pp) — Bayesian networks, hidden Markov models, forward-backward and Viterbi.
23. **Project: a hidden Markov tagger** (20 pp) — Train and decode a small tagger on open text, then compare with a discriminative baseline.

**Part V — Bayesian methods and learning theory**

24. **Bayesian regression** (15 pp) — Priors over weights, predictive uncertainty on a line.
25. **Approximate inference** (16 pp) — Laplace, MCMC and variational inference on the same small posterior; this book owns the variational method. [1]
26. **Gaussian processes** (16 pp) — Functions as a distribution, kernels as beliefs, the cubic cost.
27. **Calibration and uncertainty** (15 pp) — Reliability diagrams, temperature scaling, ensembles; a model with confident wrong answers.
28. **Learning theory** (16 pp) — PAC bounds, VC dimension and uniform convergence, each bound checked numerically on a small class. [1]
29. **Semi-supervised and active learning** (15 pp) — Pseudo-labels, consistency, and choosing what to label next.
30. **Project: Bayesian optimisation** (20 pp) — A Gaussian-process tuner for a real model's hyperparameters, against random search.

---

## One Artificial Intelligence Book 3 — Deep Learning (~495 pp)

**Part I — The tools**

1. **NumPy for deep learning** (15 pp) — Vectorising loops, views against copies, memory layout, timing the difference.
2. **PyTorch tensors** (15 pp) — Devices, dtypes, shapes and the memory a tensor really uses.
3. **JAX as the other way** (16 pp) — Pure functions, `grad`, `jit` and `vmap`; the same model in both frameworks.
4. **Autodiff from scratch** (18 pp) — A tiny scalar engine, then a tensor one, with reverse mode explained by running it.
5. **Inside autograd** (15 pp) — The graph PyTorch builds, hooks, in-place errors, `detach` and its bugs.
6. **Project: your own micro-framework** (20 pp) — Modules, parameters and an optimiser on your autodiff, tested against PyTorch's gradients.

**Part II — Training networks**

7. **Multilayer perceptrons** (15 pp) — Layers, activations, approximation, and what depth buys.
8. **Loss functions** (15 pp) — Why cross-entropy and not squared error; numerical stability of log-softmax.
9. **Initialisation** (16 pp) — Vanishing and exploding signals made visible; Xavier and Kaiming derived. [2]
10. **Normalisation** (16 pp) — Batch, layer and group norm, plus the train/eval bug that passes every test. [2]
11. **Optimisers** (16 pp) — Momentum, RMSProp, Adam and AdamW, with weight decay done wrong first. [2]
12. **Learning-rate schedules** (15 pp) — Warmup, cosine decay, the LR range test. [1]
13. **Regularisation for networks** (15 pp) — Dropout, augmentation, label smoothing, early stopping. [1]
14. **Debugging a network** (18 pp) — Overfit one batch, read gradient norms, and work through ten staged silent bugs.
15. **Project: an image classifier, twice** (20 pp) — The same classifier on your framework, then in PyTorch, with every difference explained.

**Part III — Architectures**

16. **Convolutions** (16 pp) — Filters, padding and stride, weight sharing, receptive fields. [1]
17. **CNN architectures and residual connections** (16 pp) — Depth, the degradation problem, skip connections. [2]
18. **Recurrent networks** (16 pp) — RNNs, LSTMs and GRUs, truncated backprop, exploding gradients. [2]
19. **The attention mechanism** (16 pp) — Queries, keys and values from scratch; this book owns attention, cross-attention and multi-head. [2]
20. **The encoder-decoder transformer** (16 pp) — Stacking attention with feed-forward layers and residuals, on a toy translation task. [1]
21. **Transfer learning** (15 pp) — Freezing, fine-tuning and learning-rate groups on a pretrained image model.
22. **Project: a small translator with attention** (20 pp) — Sequence-to-sequence on a toy language, with attention plotted and broken.

**Part IV — Learning with fewer labels**

23. **Autoencoders and representations** (15 pp) — Bottlenecks, denoising, what a good representation means.
24. **Contrastive learning** (16 pp) — InfoNCE, augmentations as the definition of sameness, collapse. [2]
25. **Non-contrastive and masked learning** (16 pp) — Stop-gradients, joint-embedding methods, masked autoencoders. [3]
26. **Project: self-supervised features** (20 pp) — Train without labels on small images, then measure with a linear probe.

**Part V — Why deep learning works**

27. **The generalisation puzzle** (16 pp) — Random labels, classical bounds failing, double descent. [2]
28. **Landscapes and implicit bias** (16 pp) — Loss surfaces, flat minima debates, the bias of gradient descent. [2]
29. **Infinite width and feature learning** (16 pp) — The neural tangent kernel, lazy training, and where the theory stops matching practice. [2]
30. **Project: reproduce double descent** (20 pp) — The curve on small networks, varying width, noise and training length.

---

## One Artificial Intelligence Book 4 — Reinforcement Learning (~423 pp)

**Part I — Tabular foundations**

1. **Bandits** (15 pp) — Exploration against exploitation, epsilon-greedy, UCB, Thompson sampling. [1]
2. **Markov decision processes** (15 pp) — States, actions, rewards, returns, and the Bellman equations.
3. **Dynamic programming** (15 pp) — Policy and value iteration on a gridworld you can watch converge.
4. **Monte Carlo and temporal differences** (16 pp) — Learning from episodes, bootstrapping, the bias-variance trade.
5. **Q-learning and SARSA** (15 pp) — On-policy against off-policy on the cliff walk. [1]
6. **Project: a gridworld lab** (20 pp) — All the tabular methods on one environment, with a discount and a reward bug staged.

**Part II — Deep value and policy methods**

7. **Deep Q-learning** (16 pp) — Replay, target networks, and why they are needed. [1]
8. **Improving DQN** (15 pp) — Double, dueling, prioritised and distributional variants, measured by ablation. [2]
9. **Policy gradients** (16 pp) — The derivation, REINFORCE, baselines. [1]
10. **Actor-critic and GAE** (16 pp) — Learned baselines and generalised advantage estimation. [2]
11. **TRPO and PPO** (18 pp) — Trust regions, the clipped objective, and the implementation details that matter. [2]
12. **Continuous control** (16 pp) — DDPG, TD3, SAC on simple simulated bodies. [2]
13. **Project: PPO from scratch** (20 pp) — PPO on CartPole; then remove its details one at a time and watch it fail.

**Part III — Learning from others, and planning**

14. **Imitation learning** (16 pp) — Behavioural cloning, compounding errors, DAgger. [2]
15. **Inverse RL and reward learning** (15 pp) — Recovering what a demonstrator wanted, and learning rewards from preferences; the base for Book 9. [2]
16. **Monte Carlo tree search** (16 pp) — Selection, expansion, rollouts on a small game. [1]
17. **AlphaZero** (16 pp) — Self-play, policy and value guiding search. [2]
18. **Model-based RL** (16 pp) — Learned dynamics, planning, and the error that compounds. [2]
19. **Project: AlphaZero on a small board game** (20 pp) — A complete self-play loop that runs on a laptop.

**Part IV — Frontiers**

20. **Offline RL** (16 pp) — Learning from logs, distribution shift, conservative methods. [2]
21. **Exploration at scale** (15 pp) — Count bonuses, curiosity, hard-exploration environments. [2]
22. **Control as inference** (15 pp) — RL as probabilistic inference, deriving maximum-entropy methods. [1]
23. **Multi-task, goal-conditioned and hierarchical RL** (15 pp) — Shared policies, relabelling goals, skills over time, meta-learning. [2]
24. **Multi-agent RL and self-play** (15 pp) — Non-stationarity, equilibria, population training. [2]
25. **RL theory** (15 pp) — Sample complexity and regret, each bound checked in a small MDP. [1]
26. **Project: offline RL on logged data** (20 pp) — Train from a fixed log, watch the naive method overestimate, then correct it.
