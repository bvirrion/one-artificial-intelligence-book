# 4. Project: A Puzzle-Solving Agent --- brief and source ledger

## Brief

- **Kind.** project
- **Hook.** One small program solves a sliding puzzle and a Sudoku through one interface, and prints what each method paid. On the same 8-puzzle, the blind method expands about thirty times what the good heuristic does. On a hard Sudoku, plain backtracking gives up after millions of tries where propagation takes about a thousand. Then the 15-puzzle runs it out of memory.
- **Sections.** The goal and the acceptance test; Stage 1: one interface; Stage 2: the 8-puzzle; Stage 3: the 15-puzzle; Stage 4: Sudoku as constraints; Stage 5: Sudoku as a formula; Stage 6: what each method costs.
- **Defines.** iterative deepening; pattern database.
- **Uses (defined elsewhere).** ch. 1: A*, heuristics; ch. 2: backtracking, propagation; ch. 3: DPLL, conjunctive normal form.
- **Listing arc.** acceptance test first: 200 seeded 8-puzzle instances and 20 Sudokus, every answer validated independently of the solver; 8-puzzle optimality against the exhaustive distance table of stage 2; a mutant (inflated heuristic) must fail; s01 new file: Problem protocol (initial, actions, result, goal, cost) and solve() returning plan and stats; s02 8-puzzle: BFS, misplaced tiles, Manhattan; s03 BFS from the goal over all reachable states: the exact distance table, the state count (9!/2) and the diameter, both computed; s04 an unsolvable start (failure below); the parity check; s05 15-puzzle: A* with Manhattan on growing scrambles, under a memory limit set by resource.setrlimit (failure below); s06 IDA*: memory flat, time paid in repeats; then linear conflict or a small pattern database, and what they buy, in expansions; s07 Sudoku as a CSP (ch. 2 solver); s08 Sudoku as CNF (729 variables; print clause counts) through ch. 3's DPLL; s09 the table: expansions, peak memory from tracemalloc, wall time (in MEASURED.txt), solution length, proof of optimality or none
- **Staged failures.** hangs: an unsolvable instance exhausts all 181,440 reachable states with no parity check; label as it behaves on the 15-puzzle, where it does not end; crashes: MemoryError from A* on a fully shuffled 15-puzzle under an rlimit; wrong: inflated heuristic in the agent, solved everything and lost optimality; caught only by the distance table
- **Figures.** distribution of optimal lengths over all 8-puzzle states (from s03); expansions against heuristic strength, log axis; cost table as a chart: nodes against memory for the methods
- **Lab components.** none
- **Data.** Sudoku instances generated in-house by clue removal (22 to 30 clues), plus at most one 17-clue instance if a citable public list allows it; otherwise the hardest generated one
- **Weekend problem.** The heuristic's dominance. Named result: for the 8-puzzle, the effective branching factor of each heuristic computed from the exact distance table, and the ratio of expansions at optimal length 24.
- **Facts to verify.** Johnson and Story 1879: parity of the 15-puzzle; Korf 1985 IDA*; Korf and Felner on pattern databases; Culberson and Schaeffer 1998; hardest 15-puzzle instance needs 80 moves (Brüngger et al. 1999, Korf); McGuire, Tugemann, Civario 2012: no 16-clue Sudoku; Phase A probe: 8-puzzle at 26 moves, about 159k expansions blind, 38k misplaced, 4.6k Manhattan, under a second; 15-puzzle by A* Manhattan solved up to about 80 random moves in seconds, and a 200-move scramble exceeds 400k expansions; 17-clue Sudoku: plain backtracking over 3M tries in 15 s unsolved, propagation with smallest domain first about 1.5k tries in well under a second

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Johnson and Story 1879, Notes on the "15" Puzzle, American Journal of Mathematics 397-404: half of the starting positions cannot be solved, by a parity argument | Wikipedia, 15 puzzle, citing the paper; original not read | https://en.wikipedia.org/wiki/15_puzzle | 2026-11-05 | "half of the starting positions ... are impossible to resolve" | stage 2 |
| F2 | Hardest 15-puzzle positions need 80 single-tile moves (Korf 2008, J. ACM, quoted) | Wikipedia, 15 puzzle; original not read | https://en.wikipedia.org/wiki/15_puzzle | 2026-11-05 | "the hardest 15-puzzle positions require, in fact, 80 moves" | stage 3 |
| F3 | Korf 1985, Artificial Intelligence 27(1), 97-109: iterative deepening; applied to heuristic search as IDA* | paper PDF, read for chapter 1 (ledger row F7 there) | https://cse.sc.edu/~mgv/csce580sp17/gradPres/korf_IDAStar_1985.pdf | 2026-11-05 | read for ch. 1 | stage 3 |
| F4 | Culberson and Schaeffer 1998, Pattern Databases, Computational Intelligence 14(3), 318-334 | Crossref 10.1111/0824-7935.00065, metadata | https://doi.org/10.1111/0824-7935.00065 | 2026-11-05 | record | stage 3 |
| F5 | McGuire, Tugemann and Civario, There is no 16-clue Sudoku: 17 is the smallest number of clues for a unique solution | arXiv abstract | https://arxiv.org/abs/1201.0749 | 2026-11-05 | abstract, read through search and arXiv listing | exercise 6 |

## Not from a source

Every count, every plan and every timing: printed by the steps. All Sudokus are generated here by clue removal.

## What the experiments changed from the brief

- Hook: 8-puzzle at length 24: 142,267 / 21,545 / 2,057 expansions, a factor of 69 from blind to Manhattan, not "about thirty" (the brief's probe was at another instance).
- Hook: no generated Sudoku needed millions of plain tries: at most 595,279 against 996 here. The chapter quotes those. No 17-clue instance used: greedy removal stops at 23 to 27 clues.
- Propagation in CNF: of three puzzles, two need 0 decisions, one needs 13.
- Pattern database of tiles 1-4 and the blank: 524,160 entries. It saves a factor of 3 at length 32 and only 1.6 at length 40. A 5-tile database has 5.7 million entries and took about two minutes: dropped from the listing.
- Exercise 5: counting conflicting pairs is the common mistake, and it overestimates on 7 of 181,440 states; 100 test instances all still come out optimal. Used as the point of the exercise.

## EXCLUDED

Additive pattern databases in the text (exercise 8 only). Korf and Felner 2002: no record could be fetched, not cited.

