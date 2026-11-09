# 1. State-Space Search --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Three programs cross the same weighted maze. The first visits most of the cells. The second visits a small fraction and returns the same cost. The third is faster still, and its route is longer, with no error and no warning. The only difference between the last two is a number multiplying one function.
- **Sections.** States, actions and a goal; Breadth first and depth first; When steps cost different amounts; A heuristic: A* search; Breaking the heuristic; What search costs.
- **Defines.** state space; frontier; breadth-first search; depth-first search; uniform-cost search; branching factor; heuristic; A* search; admissible heuristic; consistent heuristic.
- **Uses (defined elsewhere).** general algorithms and data structures (deque, binary heap, hash map), assumed by the series.
- **Listing arc.** s01 new file: a small maze as strings, neighbours(), print it; s02 add BFS with a deque and a parent map; print the path, its length and the cells expanded; s03 replace popleft by pop: DFS; a longer path, other counts; s04 new: remove the visited set on a maze with a loop; run under timeout from a .sh step (failure below); s05 give mud cells cost 5: BFS now minimises steps, not cost (failure below); s06 replace the deque by heapq: uniform-cost search; right cost, more cells; s07 add Manhattan distance: A*; same cost, far fewer cells; s08 new file: the four methods over 100 seeded mazes, a table of mean expansions and mean cost ratio; s09 multiply the heuristic by 3 (failure below); then weighted A* for w in 1, 1.5, 2, 5, with cost against the w-times-optimal bound; s10 new file: a five-node graph with an admissible, inconsistent heuristic; A* with a closed set returns the wrong path (failure below); reopening fixes it; s11 new file: the property test: A* against uniform-cost search on 1000 random graphs. It must fail when the heuristic is inflated (mutant in tests/); s12 new file: how b^d grows, against what fits in 1 GB of memory
- **Staged failures.** hangs: DFS with no visited set on a maze with a loop, captured from a timeout; wrong: BFS on a weighted maze, shortest in steps and dearer in cost; wrong: an inflated heuristic, faster and suboptimal; wrong: inconsistent heuristic with a closed set
- **Paper files.** Hart, Nilsson and Raphael, 1968, A Formal Basis for the Heuristic Determination of Minimum Cost Paths. Reproduction: s11 is its optimality theorem as a test. Superseded by: IDA* for memory (Korf 1985, used in ch. 4), weighted and anytime variants
- **Figures.** cells expanded by BFS and by A* on one maze, side by side, from CSV (matrix plot); weighted A*: expansions against cost ratio, with the bound drawn; schematic of f = g + h on a search frontier; the five-node graph of s10 with its h values
- **Lab components.** none
- **Data.** generated mazes, seeded
- **Weekend problem.** The warehouse robot. Weighted aisles, a Manhattan heuristic, a deadline in node expansions. Named result: the heuristic's exchange rate, expansions saved per percent of extra cost, and a check that cost never exceeds w times the optimum.
- **Facts to verify.** Hart, Nilsson, Raphael 1968: what the paper calls the consistency assumption, and its optimality statement; PDF at ai.stanford.edu or a mirror; Korf 1985 IDA* reference; Dijkstra 1959 reference, for uniform-cost search's origin

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Hart, Nilsson, Raphael 1968: IEEE Trans. Systems Science and Cybernetics 4(2), 100-107; f(n) = g(n) + h(n); Theorem 1: if h is a lower bound, A* is admissible; "admissible" = always finds an optimal path; "airline distance" example; step 4 reopens closed nodes | paper PDF, sections I and II; Crossref record | https://people.stfx.ca/jdelamer/courses/csci-564/_downloads/b2220c66675ddde471ca1795147b8e86/A_Formal_Basis_for_the_Heuristic_Determination_of_Minimum_Cost_Paths.pdf | 2026-11-05 | "We call an algorithm admissible if it is guaranteed to find an optimal path"; "Theorem 1. If h(n) <= h(n) for all n, then A* is admissible"; "Remark as open any closed node" | paper file, sources |
| F2 | The "consistency assumption" as a triangle inequality; under it "A* need never reopen a closed node"; Theorem 2 on expansions; Figure 2 as an inconsistent estimate | same paper, section III.B, III.C | https://people.stfx.ca/jdelamer/courses/csci-564/_downloads/b2220c66675ddde471ca1795147b8e86/A_Formal_Basis_for_the_Heuristic_Determination_of_Minimum_Cost_Paths.pdf | 2026-11-05 | "We shall call this assumption the consistency assumption"; "it states that A* need never reopen a closed node" | paper file |
| F3 | 1972 correction, prompted by a reader (Colman), says the optimality proof did not use the consistency assumption; SIGART Newsletter/Bulletin 37, 28-29 | correction PDF; Crossref 10.1145/1056777.1056779 | https://www.cse.sc.edu/~mgv/csce580f11/astarHNR1972.pdf | 2026-11-05 | "our proof of optimality did not use the consistency assumption at all!" | paper file, sources |
| F4 | Dechter and Pearl 1985, JACM 32(3): among algorithms admissible when estimates are optimistic, A* is not optimal; with consistent estimates it is | abstract of the paper | https://ics.uci.edu/~dechter/publications/r0.pdf | 2026-11-05 | "On this class, A* is shown to be not optimal ... if the performance tests are confirmed to cases in which the estimates are also consistent, then A* is indeed optimal" | paper file, sources |
| F5 | Dijkstra 1959, Numerische Mathematik 1, 269-271, problem 2 | paper PDF | https://courses.cs.cornell.edu/cs2110/2017sp/online/shortestPath/1959dijkstra.pdf | 2026-11-05 | "Find the path of minimum total length between two given nodes"; "in order of increasing length until Q is reached" | section "When steps cost different amounts", sources |
| F6 | Pohl 1970, Artificial Intelligence 1(3), 193-204: evaluation f = (1 - omega) g + omega h, efficiency and the weight on the heuristic | paper PDF | https://cse.sc.edu/~mgv/csce580sp17/gradPres/pohl_HeuristicSearch_Weighted1970.pdf | 2026-11-05 | "f(x) = (1 - omega) g(x) + omega h(x)"; "the reliance or weight placed on the heuristics used" | section "Breaking the heuristic", paper file, sources |
| F7 | Korf 1985, Artificial Intelligence 27(1), 97-109: iterative deepening; stores only the path; applied to heuristic search (IDA*) | paper PDF; Crossref 10.1016/0004-3702(85)90084-0 | https://cse.sc.edu/~mgv/csce580f12/gradPres/korf_IDAStar_1985.pdf | 2026-11-05 | "A depth-first iterative-deepening algorithm is shown to be asymptotically optimal along all three dimensions"; "applied to best-first heuristic search as well" | paper file, sources |
| F8 | Martelli 1977, Artificial Intelligence 8(1), 1-13: with an inconsistent admissible heuristic, A* can take exponentially many expansions | Crossref record; restated in Helmert et al. 2019 | https://webdocs.cs.ualberta.ca/~santanad/papers/2019/helmertLLOS19.pdf | 2026-11-05 | "graph search, A* can require Omega(2^n*) expansions" ; "[Martelli, 1977]" (the original paper itself was not read: only its bibliographic record and this restatement) | section "Consistency, and a closed set", sources |
| F9 | Likhachev, Gordon, Thrun 2003, ARA*: anytime search with a performance bound | NeurIPS proceedings PDF | https://proceedings.neurips.cc/paper/2003/file/ee8fe9093fbbb687bef15a38facc44d2-Paper.pdf | 2026-11-05 | "ARA*, which tunes its performance bound based on available search time" | paper file, sources |

## Not from a source

Every count and cost is printed by a step in `code/classical-ml/01-state-space-search/` and tested in its `tests/`. Propositions on breadth-first search, A*, consistency and weighted A* are derived in the chapter.

The 2^n family of exercise 8 was constructed for this book (not Martelli's own graph, which was not read) and verified by `exercises/reexpansions.py`.

## What the experiments changed from the brief

- The hook's ``small fraction'': A* with Manhattan distance expands 162 of 278 on the display maze and 71 percent of uniform-cost search over 100 mazes. Print says plainly that the saving is modest with walls and mud, and that ties account for half of the expansions on the display maze.
- The hook's ``route is longer'': the weight-3 route has fewer steps (34 against 38) and a higher cost (54 against 38). Print says dearer.
- BFS with `pop` for DFS marks cells on first sight, so the book says stack, and does not claim the recursive order.
- Goal test at generation does not fail on the mud maze, as costs depend only on the cell entered; exercise 4 turned that into its point.
- Manhattan distance with diagonals: wrong on 71 of 100 mazes, but not on the display maze.

## EXCLUDED

Nothing excluded.
