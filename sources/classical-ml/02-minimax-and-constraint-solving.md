# 2. Minimax and Constraint Solving --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** A program plays noughts and crosses perfectly by visiting every position, a little over half a million node visits for one first move. A small change of a few lines gets the same answer from a small fraction of them, and a second change sends the count lower still. Then a puzzle: eight queens by trial, then by propagation.
- **Sections.** Game trees and minimax; Alpha-beta pruning; Ordering and cutting off the tree; Constraint problems and backtracking; Propagation.
- **Defines.** game tree; zero-sum game; minimax; negamax; alpha-beta pruning; evaluation function; constraint satisfaction problem; backtracking; forward checking; constraint propagation; arc consistency.
- **Uses (defined elsewhere).** ch. 1: state space, branching factor; forward pointer only: Monte Carlo tree search (Book 4 ch. 16), the minimax game of GANs (Book 12 ch. 7).
- **Listing arc.** s01 new file: noughts and crosses: board, moves, winner; s02 add minimax, rewritten as negamax once it works; print the value of the empty board (0) and the node count; s03 add alpha-beta; same value, new count; s04 add a transposition table; count again; s05 new file: a small connect-four board, depth-limited, with an evaluation function; s06 add move ordering, centre first; node counts over 20 positions; s07 horizon: a position where depth 4 and depth 6 disagree on the best move, printed as played; s08 stage the pruning bug (failure below), and a test comparing with plain minimax on every reachable position; s09 new file: N-queens by plain backtracking, with a count; s10 add forward checking; s11 add smallest-domain-first ordering; table for N = 8, 16, 24; s12 new file: map colouring and AC-3; a problem solved without any search; s13 plain backtracking at N = 28 under a timeout from a .sh step (failure below); the propagating solver at the same N
- **Staged failures.** wrong: alpha and beta swapped at one level, or returned stale, so a player that looks fine loses to the perfect one; the exhaustive test catches it; hangs: plain backtracking on a size the propagating solver finishes at once; wrong: a depth limit with an evaluation function, confident and wrong across the horizon
- **Figures.** a small game tree with values and pruned branches, from the values s03 prints; nodes visited against search depth for three orderings, log axis; backtracking calls against N for three solvers, log axis
- **Lab components.** none
- **Data.** none
- **Weekend problem.** The minimal tree. Random uniform trees of branching b and depth d. Named result: with perfect ordering, the Knuth-Moore count b^ceil(d/2) + b^floor(d/2) - 1 of leaves, derived by hand and matched exactly by a counter; random order compared.
- **Facts to verify.** Knuth and Moore 1975 on alpha-beta: the leaf count; Shannon 1950 on chess programs (reference only); Mackworth 1977 AC-3 reference; the node count of the full noughts and crosses tree is computed here, not cited

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Knuth and Moore 1975: "any algorithm which evaluates a game tree ... must evaluate at least d^ceil(h/2) + d^floor(h/2) - 1 terminal positions"; alpha-beta achieves it if the best move is considered first at positions of types 1 and 2; Artificial Intelligence 6(4), 293-326 | paper PDF, Corollary 3; Crossref 10.1016/0004-3702(75)90019-3 | https://kodu.ut.ee/~ahto/eio/2011.07.11/ab.pdf | 2026-11-05 | Corollary 3, read in the PDF | ch. 2 section Alpha-beta; problem |
| F2 | Knuth and Moore 1975 call the one-function form "negmax" and show it equal to minimax | same paper, section 1 | https://kodu.ut.ee/~ahto/eio/2011.07.11/ab.pdf | 2026-11-05 | "the negmax approach of eq. (1)" | ch. 2 section Game trees |
| F3 | Shannon 1950: an evaluating function of a position for a machine that cannot search to the end; about 10^120 games for chess; Phil. Mag. 41(314), 256-275 | paper PDF | https://vision.unipv.it/IA1/ProgrammingaComputerforPlayingChess.pdf | 2026-11-05 | sections 3 and 4, read in the PDF | ch. 2 section Ordering |
| F4 | Mackworth 1977, Artificial Intelligence 8(1), 99-118: arc consistency defined; AC-1, AC-2, AC-3 ("the third arc consistency algorithm") | paper PDF | https://www.cs.ubc.ca/~mack/Publications/AI77.pdf | 2026-11-05 | definition and the three algorithms, read in the PDF | ch. 2 section Propagation |

## Not from a source

Every count: the tree of noughts and crosses, the 5,478 positions, the 255,168 games, the queens calls. All of them are printed by the steps and exercises.

## What the experiments changed from the brief

- The first horizon example picked (depth 4 against depth 6 disagreeing, depth 4's move losing) proved nothing: at depth 10 depth 6's move lost as well. The finder now also requires depth 6's move to survive a depth 10 search, and the chapter says so.
- Stale table: storing every value as exact leaves the root value right (0), so a root test passes. 200 of 2,064 stored values are wrong. The player loses 1 of 182 games as O, 0 of 2 as X. The swapped-window bug the brief offered is loud (root value 1), so the chapter stages the quiet one.
- Plain queens is not monotonic in N: N = 22 and N = 28 exceeded 40 s while N = 26 took 10 s. The chapter uses N = 28 under a 20 s timeout.
- Smallest domain first is not monotonic either: 79 calls at N = 32, 1,241 at N = 64, 164 at N = 100 (probe only, not printed).
- Exercise on the table's key: leaving the depth out changes nothing within one search, since a position's piece count fixes its depth; it breaks only when the table outlives a search (deepening: 26 of 30 roots).
- Flipping the sign of a won board leaves the root at 0 as well (the game where you try to lose is also a draw), yet 4,082 of 5,478 positions change. Used as exercise 2.

## EXCLUDED

Attribution of forward checking (Haralick and Elliott 1980) and of the most-constrained-variable rule: not fetched, not printed. Knuth and Moore's history of alpha-beta (McCarthy, Samuel, Newell, Brudno): read, not needed.
