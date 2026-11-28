# R7 findings (chapter 9, algorithms)
Read: 60 of 60 questions, in the shuffled order.

Chapter tests run as the brief says: `62 passed in 5.61s`. Probes in my scratch directory (`p1.py`, `p2.py`, `p3.py`).

## iq:iv3:algorithms:54  [severity: wrong]
Where: answer paragraph 4 (and the test)
Claim: "the length check at the end rejects disconnected pieces, such as $(0, 1)$ and $(2, 3)$, which pass the degree test but leave edges unwalked"
Problem: $(0, 1)$, $(2, 3)$ do not pass the degree test. Nodes 0 and 2 both have out minus in equal to 1, so `len(starts) > 1` returns `None` before any walk. The test's `assert E.rebuild([(0, 1), (2, 3)]) is None` therefore exercises the degree check, not the length check. No test reaches the length check at all. I removed it (`return path`) and ran the variant: `(0,1),(2,3)` still gives `None`, but two disjoint cycles `(0,1),(1,0),(2,3),(3,2)` give `[0, 1, 0]` (two of the four pairs). The real `rebuild` returns `None` there. Separately, `rebuild([])` raises `ValueError: min() arg is an empty sequence`.
Fix: use two disjoint cycles as the example of balanced degrees that are not connected: "such as $(0,1),(1,0),(2,3),(3,2)$, where every degree balances but the walk from 0 covers only two pairs". Add `assert E.rebuild([(0, 1), (1, 0), (2, 3), (3, 2)]) is None` to the test, so that it catches a version without the length check. Optionally guard the empty list.

## iq:iv3:algorithms:18  [severity: wrong]
Where: answer paragraph 1 / listing `iv_expr_eval.py` line 20 (`re.findall(...)`)
Claim: "`evaluate(text, env)` for numbers, names, the four operations, unary minus and parentheses, without `eval`"
Problem: `re.findall` silently skips any character that no alternative matches, so some inputs give a wrong value with no error. `evaluate("lr * .5", {"lr": 2})` returns `10.0`: the `.` is dropped and `5` is read. `evaluate("3 % 2", {})` returns `3.0`: the `%` is dropped and the leftover operand is ignored, since only `nums[0]` is returned. Configs often write `3e-4`. That raises `KeyError: 'e'`, which is at least loud. For a parser the answer defends as safe for untrusted config input (the `\iqwrong`), silent garbage is the worse failure. The random test never generates `.5`, an unknown character or two adjacent operands, so it cannot see this.
Fix: tokenise with a pattern that covers the whole input (for example `re.fullmatch`/`re.finditer` with a catch-all group that raises on anything unmatched). Accept `\d*\.\d+|\d+\.?\d*` with an optional exponent. At the end, check that exactly one number is left. Add `.5`, `3e-4` and an invalid character to the fixed cases.

## iq:iv3:algorithms:58  [severity: misleading]
Where: answer paragraph 3
Claim: "The two conditions differ only when the $k$-th and $(k+1)$-th distances differ, so a test on many distinct distances may never see it; ties expose it at once."
Problem: the first half is right, and it implies the opposite of the second half. When the distances are distinct, the $k$-th and $(k+1)$-th always differ, so the mutant is wrong for every $k$ except the last. Ties are what hide it. I checked with the mutant (`> k`). On `[0,1,3,7,15]` (distances 1,2,3,4,6,7,8,12,14,15) it returns the $(k+1)$-th distance for every $k < 10$: pairs (right, mutant) = (1,2),(2,3),(3,4),(4,6),(6,7),(7,8),(8,12),(12,14),(14,15),(15,15). On `[0,0,0,5]` (0,0,0,5,5,5) it is right for 4 of 6 values of $k$. The example `1 3 1` catches it because the 1st and 2nd distances (0 and 2) differ, not because of the tie.
Fix: "They differ exactly when the $k$-th and $(k+1)$-th distances differ, which is the usual case; only a tie at the $k$-th distance hides the mistake, so a test whose every $k$ falls inside a tie would pass it."

## iq:iv3:algorithms:19  [severity: misleading]
Where: answer paragraph 1 ("is $O(\text{output})$") and paragraph 4
Claim: "\Cref{lst:iv3:alg:nested} is $O(\text{output})$" and "`outer + cur * times` still copies, which is fine for templates but not for adversarial input such as `9[9[9[9[a]]]]`"
Problem: the copy at `]` copies `outer`, the text already decoded at the enclosing level. Many sibling groups therefore cost quadratic time. The nested example is the case that stays linear. I counted list elements copied at each `]`. For `9[9[9[9[a]]]]`, 7,380 copies give 6,561 output characters, which is linear. For `"1[a]" * 1000`, 500,500 copies give 1,000 characters. For `"2[" + "1[a]"*2000 + "]"`, 2,005,000 copies give 4,000 characters. So the listing is not $O(\text{output})$, and the adversarial example named is the wrong one. `9[9[9[9[a]]]]` is adversarial for output size (6,561 from 13), which the follow-up already handles, not for the copying.
Fix: write `outer.extend(cur * times); cur = outer` (or `outer += cur * times`) to make it $O(\text{output})$ as claimed. Or keep the code and say "$O(\text{output})$ except that each closing bracket copies the outer text: many sibling groups, such as `1[a]` repeated $m$ times, cost $O(m^2)$".

## iq:iv3:algorithms:3  [severity: minor]
Where: answer paragraph 3, and the test
Claim: "That empty case is the one that catches an off-by-one: the mutant reads the table as if the bounds were inclusive"
Problem: the inclusive-bounds mutant is wrong on every non-empty rectangle too, so the empty case is not what catches it. The test itself catches it on $[0,2)\times[0,2)$, never on the empty rectangle. The test never runs the mutant on `query(2, 3, 2, 9)`. Its 500 random rectangles use `r.sample(..., 2)`, so they are never empty. As written, the stem's question ("which mistake does a test with an empty rectangle catch?") is answered with a mutant that the empty rectangle is not needed to catch. What the empty case does pin down is the half-open convention: under inclusive reading, `[2,2)` returns row 2's sum instead of 0.
Fix: say that the empty rectangle pins the half-open convention, since the inclusive reading returns a whole row for $[2,2)$. Add `assert inclusive(rs.P, 2, 3, 2, 9) != 0` so the test shows the catch the text claims.

## iq:iv3:algorithms:53  [severity: minor]
Where: answer paragraph 1 (cost) and the docstring
Claim: "$O(\text{text} + \text{total length of the words} + \text{matches})$"
Problem: the build merges output lists by copying (`out[v] = out[v] + out[fail[v]]`), so it costs the sum of all output-list sizes, which can be superlinear in the total word length. I probed with the words $x, xx, \ldots, x^{\sqrt m}$ plus $x^m$. For $m$ = 400, 1600 and 6400, the total word lengths are 610, 2,420 and 9,640, and the merged list sizes are 7,811, 63,221 and 508,841, growing as $m^{1.5}$. The scan is as stated; the build is not.
Fix: either state the build as $O(\text{total} + \sum_v |\text{out}_v|)$, or mention dictionary (output) links: each node points to the nearest node on its failure chain that ends a word. That keeps the build linear, and the scan walks those links to report matches.

## iq:iv3:algorithms:22  [severity: minor]
Where: \iqwrong
Claim: "Classic wrong answer: Writing a breadth-first order with markers but stopping at the last real node. That works, if the reader knows to stop; trailing markers dropped must be implied."
Problem: the box is titled "Classic wrong answer", and its text says the method works. It is a correct and common serialisation: level order with trailing nulls trimmed is LeetCode's own format. It meets every requirement in the stem, so it is neither wrong nor a violated constraint, unlike the chapter's other "correct, but..." entries, which break a stated cost bound.
Fix: replace it with a really wrong one. For example, "a preorder with a marker only for a missing left child": a node with only a right child cannot then be told apart from a leaf followed by a sibling. Or move the BFS remark to the body as an equally valid alternative.

## iq:iv3:algorithms:49  [severity: minor]
Where: answer paragraph 5 (and the test's `ac.suggest("") == []`)
Claim: "an unknown prefix and the empty prefix return nothing"
Problem: the stem asks for "the three most frequent queries with that prefix". Every query has the empty prefix, so by the stem `suggest("")` should return the global top three. The scan the answer says it tests against (`q.startswith(p)`) would give that too. The test special-cases `""` to assert the opposite. The root never gets a `""` best list because `add` only updates the nodes below the root.
Fix: also update `self.root` in `add` (one more sorted list at the root), and assert `suggest("")` against the scan. Or state explicitly that an empty prefix is treated as "no suggestion" by design, not as the scan's answer.

## iq:iv3:algorithms:43  [severity: minor]
Where: answer paragraph 3
Claim: "That is the same reason a backward pass multiplies vector--Jacobian products rather than forming Jacobians: reverse-mode differentiation is the cheap bracketing of a chain whose last factor is a single row."
Problem: in this chain the last factor is a single column ($512 \times 1$), and the winning bracketing multiplies matrix by vector from the right. In the usual convention that is the Jacobian-vector (forward-mode) pattern, not the vector-Jacobian one. The sentence names a row where the example has a column, so a reader can come away with the two modes swapped. The principle (start from the vector end, so every intermediate is a vector) is right.
Fix: "the same principle as automatic differentiation: start from the end of the chain that is a vector. Reverse mode does this when that vector is the loss gradient, a row on the left; here, by transposition, it is the column on the right."

## iq:iv3:algorithms:14  [severity: minor]
Where: answer paragraph 3
Claim: "the stretch from the start to the candidate has a total equal to the overall total minus a non-negative number; the deficit accumulated before the candidate is exactly covered."
Problem: this shows only that the balance at the end of the tour is $\ge 0$. It does not show that the balance never goes negative part-way through the prefix before the candidate, which is what "never goes negative" needs. The missing step is that the prefix is a union of failed stretches. Within each failed stretch the running sum stays $\ge 0$ until its last step, so the running sum over the whole prefix is never below its final value $P$. The balance at any point of the prefix is therefore at least $S_{\text{tail}} + P = \text{total} \ge 0$.
Fix: add that sentence.

## iq:iv3:algorithms:36  [severity: minor]
Where: question / answer paragraph 1
Claim: "If one token of a 100-token document changes, what is the overlap?" answered "$91/101$"
Problem: the answer depends on the token's position, and the stem does not give it. I probed with `jaccard`, changing position $p$ of `range(100)`. At $p$ = 0 or 99 the overlap is 0.979 ($95/97$). At $p$ = 2 or 97 it is 0.939. Only for $4 \le p \le 95$ is it $91/101$. The answer silently assumes position 50.
Fix: in the stem, "one token in the middle"; or in the answer, "for a token at least $k-1$ from either end; at the very ends only one shingle changes, $95/97$".

## iq:iv3:algorithms:56  [severity: minor]
Where: answer paragraph 3
Claim: "The mutant charges $g_o$ for every gap position, so the gap of three costs $-9$ and the score falls below 5."
Problem: the stem asks what happens, and the answer gives no number. The score becomes 1: with $g_e = g_o = -3$, `align_score("ACGTTTAC", "ACGAC", gap_extend=-3)` returns 1. The other consequence, that one gap of three and three scattered gaps then cost the same so nothing favours the single gap, is the point a candidate is expected to make. It is said only by contrast, in the previous paragraph.
Fix: "the score falls to $10 - 9 = 1$, and a single gap of three is no longer preferred to three scattered gaps: the gap cost has become linear".

## iq:iv3:algorithms:32  [severity: minor]
Where: answer paragraph 2
Claim: "the heap holds $k$ waiting items plus the newest, $k + 1$ candidates: every item from position $j$ to $j + k$ of the input that has not been output."
Problem: the candidates are every item read so far, from input positions 0 to $j+k$, that has not yet been output. That is not the same as the items from positions $j$ to $j+k$. An item from before position $j$ that belongs later in sorted order is still in the heap. The conclusion holds, but the description of the set is false as stated.
Fix: "every item among the first $j + k + 1$ of the input that has not been output, and the item that belongs at sorted position $j$ is at most $k$ places away, so it is among them."

No finding: iq:iv3:algorithms:40, 26, 25, 4, 50, 39, 20, 7, 23, 60, 5, 27, 37, 52, 45, 10, 57, 44, 8, 17, 28, 35, 29, 46, 59, 51, 31, 11, 9, 2, 34, 6, 24, 42, 47, 41, 38, 55, 15, 21, 12, 48, 16, 33, 13, 30, 1
