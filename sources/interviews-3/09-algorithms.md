# 9. Algorithms --- brief and source ledger

## Brief

- **Kind.** questions: 60, 50 pp
- **Hook.** General algorithms and data structures at the level these rounds report, in new problems: arrays and hashing, stacks, queues and heaps, trees and graphs, dynamic programming, binary search and sorting, and small designs. Settings come from the work where they fit (token streams, logs, job graphs, shards), never at the cost of a clear problem.
- **Sections.** Arrays, hashing and windows: prefix sums, two pointers, sliding windows, counting (10); Stacks, queues and heaps: monotonic stacks, merging sorted streams, top-k with updates, scheduling (8); Trees and graphs: traversals, topological order of a job graph, shortest paths, union-find, tries (12); Dynamic programming: sequences and alignments, intervals, knapsack-like choices, decoding a lattice (10); Binary search and sorting: search on the answer, selection, merging runs that do not fit in memory (8); Small designs: caches with an eviction rule, an autocomplete index, rolling hashes, interval stores, an iterator over shards (12).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** none in this series: the series assumes them (OUTLINE.md, open points); the One Computer Science Book series teaches them.
- **Listing arc.** stars 12/24/16/8; tags MLE, infra, inference, applied, research, DS; any; languages Python (C++20 where a stem asks); keep clear of the interviewq boxes, exercises and weekend problems of every lesson book (whole-text eight-word test); One Quant Book 20 ch. 1 (80 classic algorithm questions: LRU, window maximum, running median, two-sum, reservoir sampling, top-k, intervals, union-find, Dijkstra, edit distance and more), whose problems are not repeated; and of Book 20 (interviews-1) and Book 21 (interviews-2, same run) stems; One Quant Book 20 (../one-quant-book/parts/interviews-3/), checked by a scratch script until the gate covers it
- **Data.** python/iv_*.py; every solution against a brute force on seeded random cases, plus the edge cases the stem names; costs checked by operation counts where an answer states one
- **Facts to verify.** none expected: every claim is code run and asserted by the chapter's tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in a stem or an answer is computed by the chapter's `python/` files and asserted by `code/interviews-3/09-algorithms/tests/test_solutions.py`: each solution against a brute force on seeded random cases and on the edge cases its stem names, each mutant (the classic wrong version, written inline or patched in with `patched()`) shown to fail, and every stated cost counted by an operation counter, never timed. The measured figures quoted in answers are pinned there: the consistent-hashing loads (1.101 and 0.8855 of the mean with 100 points, 2.5415 with one), the 8.8 % and 90.675 % of keys moved, the count-min overcounts (mean 4.38 and largest 30 with 5 rows of 2,719; mean 13.18 and largest 50,725 for one row of the same memory; mean 291.47 for the largest-row mutant; 14,731 distinct ids), the CLOCK miss counts (101 and 150), the string-buffer copies (2,001,000), the matrix-chain costs, and the replica-spread mutant's endless loop under a two-second alarm. Bounds quoted from the literature without a test are stated as known results only where an answer needs them (greedy list scheduling within 2 - 1/m, largest-first two-way split within 7/6, first-fit decreasing within 11/9, Kruskal's cut property, Markov's inequality for count-min).
