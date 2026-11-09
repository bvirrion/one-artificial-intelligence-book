# 5. Q-Learning and SARSA --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Two learners on a cliff edge. One learns the short path along the drop and earns less while learning; the other learns the long safe path and earns more. Then you test both with exploration turned off, and the ranking flips. Each number is right; they answer different questions.
- **Sections.** Control: from values to actions; SARSA; Q-learning; On-policy against off-policy; What convergence needs.
- **Defines.** SARSA; Q-learning; expected SARSA; behaviour policy; target policy; on-policy; off-policy; greedy in the limit with infinite exploration.
- **Uses (defined elsewhere).** epsilon-greedy (ch. 1); TD error, bootstrapping (ch. 4); Bellman optimality equation (ch. 2); value iteration, as the ground truth (ch. 3); stochastic approximation step-size conditions (Book 1 ch. 26, recalled).
- **Listing arc.** s01 new file: the 4 x 12 cliff walk with reset and step, map printed, and V* from value iteration; s02 tabular Q and epsilon-greedy, one episode with no learning; s03 SARSA loop; training return over 500 episodes; s04 greedy path printed from SARSA's Q; s05 Q-learning: one line differs in the target; training return; s06 greedy path from Q-learning's Q, against the shortest route; s07 100 runs: online return during training, and greedy test return, for both methods; s08 sweep epsilon: the online gap narrows with epsilon, measured; s09 expected SARSA: the third line, over 100 runs and several step sizes; s10 decay epsilon to 0 and the step size: all three reach Q*, gap printed against value iteration; s11 windy or slippery cliff: does the ranking of s07 hold? (a second point); s12 Q-learning from a uniformly random behaviour policy: it still learns Q*, SARSA does not (off-policy made visible)
- **Staged failures.** wrong: Q-learning judged worse from the training curve alone; nolearn: epsilon = 0 with an all-zero table: the first action repeats, the agent never finds the goal; wrong: SARSA samples a fresh next action for the target and another for the step: it stops being SARSA and the gap shrinks, with no error; wrong: target bootstraps through the terminal state: the cliff costs less than it should
- **Paper files.** Watkins and Dayan, 1992, Q-learning. Reproduction: s10's convergence to Q* under the paper's conditions, and what fails when the step size stays constant; Rummery and Niranjan 1994 in the text for SARSA
- **Figures.** the cliff map with both learned paths (TikZ from run data); online return against episode, 100 runs, with band; greedy test return for each method; max-norm error to Q* against episode, with epsilon decay
- **Lab components.** none
- **Data.** No data. CPU: plain Python tables, about 1 s per run of 500 episodes; 100 runs per comparison, under 60 s per step (vectorise over runs if needed).
- **Weekend problem.** A delivery drone on a narrow corridor with a costly drop, in numbers small enough to do by hand. Named result: the price of exploring, in closed form for the cliff, the online return of the short path as a function of epsilon, and the epsilon at which the safe path earns more.
- **Facts to verify.** Watkins 1989 thesis, and Watkins and Dayan 1992, Machine Learning 8: conditions and statement of the theorem; Rummery and Niranjan 1994, CUED/F-INFENG/TR 166: on-line Q-learning, the name SARSA comes later; van Seijen et al. 2009: expected SARSA; Sutton and Barto example 6.6: the cliff's dimensions and rewards; Singh et al. 2000: GLIE and SARSA's convergence; Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., 2018, author-hosted PDF: section numbers and example numbers for anything we compare with

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Example 6.6: 4 by 12 grid, undiscounted, -1 on all moves, stepping into the cliff gives -100 and "sends the agent instantly back to the start", epsilon-greedy at 0.1; Q-learning learns the path along the edge and Sarsa the longer safer one | Sutton and Barto, 2nd ed., Example 6.6 | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | read in the PDF | Control: from values to actions |
| F2 | Rummery and Niranjan introduced the rule in 1994 with neural networks as "Modified Connectionist Q-learning"; the name Sarsa is due to Sutton 1996 | Sutton and Barto, 2nd ed., notes to 6.4 (primary paper not read) | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "The Sarsa algorithm was introduced by Rummery and Niranjan (1994)... The name Sarsa was introduced by Sutton (1996)" | SARSA |
| F3 | Q-learning is due to Watkins 1989 | Sutton and Barto, section 6.5; Watkins and Dayan 1992, introduction (thesis not read) | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "(Watkins, 1989)" in both | Q-learning; paper file |
| F4 | Expected Sarsa: convergence properties and conditions under which it beats the others are credited to van Seijen et al. 2009 | Sutton and Barto, notes to 6.6 (primary paper not read) | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "van Seijen, van Hasselt, Whiteson, and Weiring (2009) when they established Expected Sarsa's convergence properties and conditions under which it will outperform" | On-policy against off-policy |
| F5 | Theorem: bounded rewards, learning rates in [0,1), the two sums over the times a pair is tried, then Q_n to Q* with probability 1, all pairs; proof by the action-replay process, card image; 0 <= gamma < 1; warning that other representations may not converge; extensions to non-discounted absorbing processes and many updates at once. The sum conditions were an image in the text extraction; their form is confirmed by the paper's section 3 and by Sutton and Barto | Watkins and Dayan, Machine Learning 8, 279-292, 1992 | https://link.springer.com/article/10.1007/BF00992698 | 2026-11-05 | read in a PDF copy of the paper | What convergence needs; paper file |
| F6 | GLIE definition, the name, epsilon_t(s) = c/n_t(s) for 0 < c < 1, Theorem 1 for SARSA(0) with the step conditions, and the lemma's origin in Jaakkola et al. 1994, Tsitsiklis 1994 | Singh, Jaakkola, Littman, Szepesvari, Machine Learning 38, 287-308, 2000 | https://sites.ualberta.ca/~szepesva/papers/singh98convergence.pdf | 2026-11-05 | read in the PDF | What convergence needs; paper file |

## What the runs changed

- Stated plan: the "fresh next action" SARSA as a wrong failure. It does not fail (medians -25.1 and -24.8, test -17 both), so it is told as a claim that the measurement refuted.
- The all-zero table only stalls without a move cost; with -1 per move it finds -13. Both are shown.
- Falls that end the episode do not change the path at cost 100; they make the agent jump at cost 10. Both are shown.
- The hook's flip vanishes on a slippery cliff: medians inside each other's intervals.
- GLIE decay on the plain cliff reaches the 13-move path in 0 of 100 runs at 3,000 episodes, with or without a decaying step; the prose says the theorem is about the limit and that we have not tested why.
- A slip of chance epsilon has the same value as the best exploring policy at epsilon: found by comparing two exercise tables, then proved in exercise 7.
- The noiseless 1/n update is about as slow as the sampled one (4.71 against 5.07), so slowness there is not noise.
