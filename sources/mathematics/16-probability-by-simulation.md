# 16. Probability by Simulation --- brief and source ledger

## Brief

- **Kind.** lesson (15 pp)
- **Hook.** In a room of 23 people, are two birthdays more likely than not to match? Nearly everyone says no. Ten lines say 0.507, and the same idea finds collisions in a billion hashes.
- **Sections.** Frequencies; Events as boolean arrays; How wrong is a simulation?; Conditioning is keeping rows; Independence; Reseeding and other ways to fool yourself; Total probability and the chain rule.
- **Defines.** sample space; event; probability; conditional probability; independent events; conditional independence; law of total probability.
- **Listing arc.** s01 numpy's default_rng with a seed; roll dice; frequencies; s02 an event as a boolean array; P(sum = 7), simulated and by enumeration; s03 the estimate at N = 100 to 1e6: the error falls about like 1/sqrt(N), only measured here (ch. 20 proves it); s04 birthdays: simulation against the exact product; s05 complement and union: at least one six; inclusion-exclusion; s06 conditioning is keeping rows: P(A | B) by filter, against the formula; s07 P(A | B) and P(B | A) side by side: not the same number; s08 two children: at least one boy, then the elder is a boy, 1/3 and 1/2. What you learned decides; s09 Monty Hall simulated; then a host who opens at random, where switching no longer helps. Modelling the process is the content; s10 independence as a product test; pairwise independent but not jointly (XOR); s11 default_rng(0) inside the loop: every draw is the same, and the dice agree perfectly; s12 parallel streams: reusing one seed across workers against SeedSequence.spawn; s13 conditioning on a rare event with few samples: an empty slice, nan and a warning; s14 conditional independence: two tests independent given the cause, dependent without it (ch. 19 and 22 need this); s15 total probability and the chain rule, as sampling in stages; Laptop: instant, at most 1e7 samples
- **Staged failures.** wrong: reseeding inside a loop; wrong: one seed reused across workers; wrong: nan from conditioning on an empty set; wrong: a host modelled wrongly, so the answer changes
- **Figures.** chart: error of the estimate against N, log-log; chart: birthday probability against group size, with exact and simulated; schematic: conditioning as a shrinking sample space
- **Data.** Synthetic.
- **Weekend problem.** The birthday attack. Named result: the square-root collision law, a first collision near 1.18 sqrt(N), simulated up to a size the laptop allows, then read at N = 2^64 for a dataset deduplicated by hash (Book 6 ch. 5 recalls it).
- **Facts to verify.** NumPy Generator and SeedSequence docs (the default bit generator); vos Savant's Monty Hall column only if mentioned by name, with a source

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | NumPy's default bit generator is PCG-64. | NumPy documentation, Bit generators | https://numpy.org/doc/stable/reference/random/bit_generators/index.html | 2026-11-05 | "PCG-64 - The default." | Frequencies; omsources |
| F2 | NumPy recommends spawning generators via SeedSequence for parallel streams; a generator also has spawn; collision chance about n^2 2^-128 for n streams. | NumPy documentation, Parallel random number generation | https://numpy.org/doc/stable/reference/random/parallel.html | 2026-11-05 | "about n^2 * 2^-128 where n is the number of streams spawned" | Failure, one seed reused; omsources |

## Not from a source

Monty Hall appears as "a classic puzzle", with no name or attribution. SHA-256 appears as a tool only. All numbers are printed by the steps or scripts.

## What the experiments changed

- P(A | B) with B = first die at least 5: a sum of 7 does not change, which came out when reading the output, so s06 adds sum = 11, whose chance triples.
- Medians over sqrt(N): 1.176, 1.195, 1.193, against 1.177. The problem says how far a third digit can be trusted from these run counts.
- A 2^32 run at 100 runs stays under a few seconds and a few MB; 2^64 is read from the formula, not run, and the problem says so.
