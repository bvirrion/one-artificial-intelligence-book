# 11. Unsupervised Learning --- brief and source ledger

## Brief

- **Kind.** questions: 20, 10 pp
- **Hook.** Learning without labels: k-means and its failures, PCA and what embeddings plots hide, EM for mixtures, and graphical models with a Viterbi pass by hand.
- **Sections.** Clustering: k-means steps, initialisation, choosing k, shapes k-means cannot find (6); PCA and embeddings: variance explained, scaling, what t-SNE and UMAP distances mean (5); Mixtures and EM: responsibilities by hand, why the likelihood never falls, degenerate components (5); Graphical models: independence in a Bayesian network, an HMM's forward pass and Viterbi (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B2.19; B2.20; B2.21; B2.22; B2.23.
- **Listing arc.** stars 6/8/5/1; tags DS, MLE, research; any; keep clear of the interviewq boxes of B2.19-23
- **Data.** numpy k-means and EM on generated points; exact forward and Viterbi on a small HMM
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-1/11-unsupervised/tests/test_solutions.py`: Lloyd's steps and the exact one-dimensional dynamic programme against brute force, an EM step, the forward, backward and Viterbi passes on the two-state model, and seeded simulations of high-dimensional distances, unstable principal directions, noise eigenvalues and ring-shaped clusters.

- near-ok iq:iv1:unsupervised:5 iq:cml:graphical-models:1: Book 2 asks why a network needs fewer numbers in general; ours counts them for a five-variable chain and a five-variable collider.
- near-ok iq:iv1:unsupervised:18 iq:cml:clustering:5: Book 2 asks when to use single against complete linkage; ours sizes the distance matrix for a million points and computes single linkage through a minimum spanning tree.
