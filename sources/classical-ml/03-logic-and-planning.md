# 3. Logic and Planning --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Ten pigeons do not fit in nine holes, and a child can tell you why. A logic solver needs millions of steps to agree. The same solver finds a plan for a tower of blocks at once, from a few hundred clauses, by a route that sounds absurd: write the whole plan as one formula, then ask if it can be true.
- **Sections.** Propositions and entailment; SAT and DPLL; What makes SAT hard; Classical planning as search; Planning as satisfiability.
- **Defines.** entailment; conjunctive normal form; Boolean satisfiability; DPLL; unit propagation; classical planning; STRIPS; frame axiom.
- **Uses (defined elsewhere).** ch. 1: A*, heuristic; ch. 2: backtracking, constraint propagation; forward pointer only: model-based planning (Book 4 ch. 18), agent planning (Book 16 ch. 16).
- **Listing arc.** s01 new file: formulas as nested tuples, an evaluator; s02 add entailment by truth table, with a count of rows (2^n); s03 new file: clauses as lists of integers; brute force; s04 replace brute force by DPLL with unit propagation; count decisions; s05 new file: random 3-SAT, n = 30 to 50, across clause/variable ratios: fraction satisfiable and median decisions; s06 pigeonhole for n = 6 to 10, decisions against n, under a cap (failure below); s07 new file: blocks world in STRIPS: preconditions, add and delete lists, apply; s08 add forward BFS planning, with a plan validator independent of the planner; s09 add a goal-count heuristic and A*; expansions compared; is it admissible? (exercise); s10 drop the delete lists (failure below); the validator rejects the plan; s11 new file: encode blocks world for horizon T as clauses; print counts of variables and clauses; s12 solve for T = 1, 2, ... with s04's DPLL; decode and validate the plan; s13 drop the frame axioms (failure below); s14 table: forward search against SAT for 3 to 5 blocks
- **Staged failures.** hangs: pigeonhole with n = 10 or more, decisions growing about factorially, under a cap; wrong: planner with no delete lists, a block in two places, a short plan that passes a test on plan length only; wrong: encoding with no frame axioms, the solver answers fast, and blocks teleport
- **Paper files.** Kautz and Selman, 1992, Planning as Satisfiability. Reproduction: s11 to s14 at small scale. Their hard instances were not reproduced. Superseded by: conflict-driven solvers and domain-specific heuristic planners. Fallback if the PDF cannot be read: Fikes and Nilsson 1971, STRIPS
- **Figures.** 3-SAT: fraction satisfiable and median decisions against clause ratio; pigeonhole decisions against n, log axis; one plan as a strip of block states, drawn from a run
- **Lab components.** none
- **Data.** none
- **Weekend problem.** Hard at the edge. Generate 3-SAT by ratio. Named result: the measured hardness peak and the ratio where half the instances are satisfiable, for n = 30, 40, 50, against the published threshold, and why small n blurs it.
- **Facts to verify.** Cook 1971 NP-completeness reference; Davis, Logemann, Loveland 1962; empirical 3-SAT threshold near 4.26 (Selman, Mitchell, Levesque; Crawford and Auton), find a source for the value; Haken 1985: resolution proofs of pigeonhole are exponential; Moskewicz et al. 2001 Chaff, conflict-driven solving, as what superseded DPLL; Kautz and Selman 1992 PDF at cs.cornell.edu reachable (checked 2026-11-05): read it for the encoding

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Kautz and Selman 1992, ECAI: planning as model finding rather than deduction; any model of the axioms must be a valid plan; state and action variables per time index; preconditions implied by the action; at most one action at a time, some action at each time; frame axioms; anomalous models of the deductive axioms | paper PDF, pages 1, 4, 5, rendered and read (pdftotext gives garbage on its Type 3 fonts) | http://www.cs.cornell.edu/selman/papers/pdf/92.ecai.satplan.pdf | 2026-11-05 | sections 2 to 4 | paper file; section Planning as satisfiability |
| F2 | Same paper, tables 2 and 3: GSAT and DP on planning formulas, largest "huge" 996 variables and 15,521 clauses; DP is called the most widely used algorithm; planning formulas 99 percent Horn | same PDF, pages 8, 9, 10, rendered and read | http://www.cs.cornell.edu/selman/papers/pdf/92.ecai.satplan.pdf | 2026-11-05 | table 2 and section 6 | paper file |
| F3 | Crawford and Auton 1996, Artificial Intelligence 81, 31-57: experiments from 20 to 300 variables; c = 4.258 v + 58.26 v^(-2/3); predicted asymptotic ratio near 4.258 | paper PDF | https://www.dcs.gla.ac.uk/~pat/jchoco/entropy/papers/crawford.pdf | 2026-11-05 | fit (3) and the conclusions | section What makes SAT hard; problem |
| F4 | Davis, Logemann and Loveland, CACM 5(7), 394-397, 1962, A machine program for theorem-proving | Crossref record 10.1145/368273.368557 | https://doi.org/10.1145/368273.368557 | 2026-11-05 | metadata only; Kautz and Selman page 8 and Moskewicz et al. describe the procedure | omsources |
| F5 | Boolean satisfiability is NP-complete (Cook-Levin theorem); Cook 1971, The complexity of theorem-proving procedures, STOC 151-158 | Crossref 10.1145/800157.805047, and Wikipedia statement | https://en.wikipedia.org/wiki/Cook%E2%80%93Levin_theorem | 2026-11-05 | "states that the Boolean satisfiability problem is NP-complete" | section What makes SAT hard |
| F6 | Haken 1985, TCS 39, 297-308: exponential lower bound for resolution on the pigeonhole principle | Crossref 10.1016/0304-3975(85)90144-6 for the record, Wikipedia for the statement; the paper itself was not reachable (403) | https://en.wikipedia.org/wiki/Proof_complexity | 2026-11-05 | "Haken (1985) proved an exponential lower bound for Resolution and the pigeonhole principle." | section What makes SAT hard |
| F7 | Moskewicz et al. 2001, Chaff, DAC 530-535: efficient Boolean constraint propagation and a low-overhead decision strategy, one to two orders of magnitude on difficult benchmarks | paper PDF, abstract | https://www.princeton.edu/~chaff/publication/DAC2001v56.pdf | 2026-11-05 | abstract | paper file |
| F8 | Fikes and Nilsson 1971, STRIPS, Artificial Intelligence 2, 189-208: add list and delete list of an operator, world models as sets of clauses | SRI Technical Note 43 (precursor), pages on operators; Crossref DOI 10.1016/0004-3702(71)90010-5 | https://www.cs.uky.edu/~sgware/reading/papers/fikes1972strips.pdf | 2026-11-05 | "This list is called the add list"; "the delete list" | section Classical planning |

## Not from a source

Every count in the chapter. The Sussman arrangement of three blocks is named after the anomaly in Kautz and Selman's table ("anomaly"); we print only our plan.

## What the experiments changed from the brief

- Hook: pigeonhole decisions came out as exactly holes! - 1 (5, 23, 119, 719, 5039, 40319, and 362879 at 9 in a trial run). The hook quotes nine pigeons in eight holes (40,319); 10 holes hangs under a 30 s timeout.
- Planning as satisfiability is not faster here: reversing a tower, forward search is thousands of times quicker than our SAT route, as clause counts explode (872, 5899, 28289) through at-most-one pairs. The chapter says so: its use is the encoding, and a real solver changes this.
- No delete lists: the plan has length 3, like the true optimum, so a length test passes; it fails in execution.
- The half point at n = 30, 40, 50 (4.53, 4.43, 4.33) follows the published fit (4.46, 4.38, 4.34), though the peak sits on a coarse grid.

## EXCLUDED

GSAT and local search: read in the paper file only, no experiment. Conflict-driven clause learning: named as what came after, not taught.

