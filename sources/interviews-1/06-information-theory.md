# 6. Information Theory --- brief and source ledger

## Brief

- **Kind.** questions: 20, 10 pp
- **Hook.** Entropy, cross-entropy and KL as numbers a candidate should produce at once: losses in nats and bits, perplexity, the direction of a KL, mutual information and what compression bounds say.
- **Sections.** Entropy and code length: bits per symbol, Huffman against entropy, uniform and peaked cases (5); Cross-entropy in practice: loss at initialisation, nats against bits, perplexity, label-smoothing floors (5); KL divergence: asymmetry, forward against reverse, Gaussians, a KL penalty's size (5); Mutual information and bounds: data processing, MI from a table, compression as modelling (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.23; B1.24; B5.1; B5.25; B9.8.
- **Listing arc.** stars 6/8/5/1; tags research, pretraining, post-training, evals; any; keep clear of the interviewq boxes of B1.23-24, B5.1 and B5.25
- **Data.** exact entropies and KLs; a small arithmetic-coding or Huffman check against the entropy bound
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-1/06-information-theory/tests/test_solutions.py`: exact entropies and divergences, a Huffman coder, numerical integration of the Gaussian fits, and seeded simulations of the plug-in bias, the KL estimators and the InfoNCE ceiling.

- near-ok iq:iv1:information-theory:6 iq:mth:the-chain-rule-on-graphs:1: shared symbols only; ours is entropies of a die and its parity, Book 1's a gradient on a computation graph.
- near-ok iq:iv1:information-theory:14 iq:lm:tokenisers:6: shared words "validation losses, nats per token" only; ours is the convexity bound on an averaged ensemble, Book 5's a comparison across tokenisers. (A first draft of question 14 did compare tokenisers and was replaced for being too close to Book 5's boxes.)
