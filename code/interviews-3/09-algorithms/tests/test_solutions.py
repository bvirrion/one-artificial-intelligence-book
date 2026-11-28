"""Book 22, chapter 9 (Algorithms): every answer against a brute force on seeded random cases.

Each test also checks the edge cases the stem names and runs a mutant, the classic wrong version written inline or
patched in, which the same check must catch. Costs an answer states are checked by counting operations, never by
timing.
"""

import heapq
import itertools
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))

NONNUMERIC = {}


def patched(module, old, new, more=()):
    """A copy of python/<module>.py with one text replaced (or more): the classic wrong version, as its own module."""
    import types

    src = (HERE.parent / "python" / f"{module}.py").read_text()
    for o, n in more:
        assert src.count(o) == 1, o
        src = src.replace(o, n)
    assert src.count(old) == 1, old
    mod = types.ModuleType(module + "_mutant")
    exec(compile(src.replace(old, new), module + "_mutant", "exec"), mod.__dict__)
    return mod


def rng(seed):
    return random.Random(seed)


# ---------------------------------------------------------------- one star
def t_dup_pairs():
    import iv_dup_pairs as D

    r = rng(1)
    for _ in range(200):
        h = [r.randrange(8) for _ in range(r.randrange(0, 30))]
        brute = sum(h[i] == h[j] for i in range(len(h)) for j in range(i + 1, len(h)))
        assert D.duplicate_pairs(h) == brute
    assert D.duplicate_pairs(["a", "b", "a", "a", "c", "b"]) == 4  # 3 among the a's, 1 for the b's
    assert D.duplicate_pairs([]) == 0

    def per_group(h):  # the mutant: counts the duplicates, not the pairs
        return sum(c - 1 for c in Counter(h).values())

    assert per_group(["a", "b", "a", "a", "c", "b"]) == 3


def t_pad_to_end():
    import iv_pad_to_end as P

    r = rng(2)
    for _ in range(300):
        t = [r.choice([0, 0, r.randrange(1, 9)]) for _ in range(r.randrange(0, 20))]
        want = [x for x in t if x] + [0] * t.count(0)
        got = list(t)
        assert P.pad_to_end(got) == len(t) - t.count(0) and got == want
    t = [0, 5, 0, 0, 3, 7, 0, 1]
    P.pad_to_end(t)
    assert t == [5, 3, 7, 1, 0, 0, 0, 0]

    def swap_with_last(a):  # the mutant: fills each hole from the end, which breaks the order
        lo, hi = 0, len(a) - 1
        while lo < hi:
            if a[lo] == 0:
                a[lo], a[hi] = a[hi], a[lo]
                hi -= 1
            else:
                lo += 1

    t = [0, 5, 0, 0, 3, 7, 0, 1]
    swap_with_last(t)
    assert t[:4] == [1, 5, 7, 3] and t[:4] != [5, 3, 7, 1]


def t_rect_sum():
    import iv_rect_sum as R

    r = rng(3)
    mask = [[int(r.random() < 0.7) for _ in range(13)] for _ in range(7)]
    rs = R.RectSum(mask)
    for _ in range(500):
        r0, r1 = sorted(r.sample(range(8), 2))
        c0, c1 = sorted(r.sample(range(14), 2))
        assert rs.query(r0, c0, r1, c1) == sum(mask[i][j] for i in range(r0, r1) for j in range(c0, c1))
    assert rs.query(2, 3, 2, 9) == 0 and rs.query(0, 0, 7, 13) == sum(map(sum, mask))

    def inclusive(P, r0, c0, r1, c1):  # the mutant: reads the table as if the bounds were inclusive
        return P[r1 + 1][c1 + 1] - P[r0][c1 + 1] - P[r1 + 1][c0] + P[r0][c0]

    assert inclusive(rs.P, 0, 0, 2, 2) == sum(mask[i][j] for i in range(3) for j in range(3)) != rs.query(0, 0, 2, 2)
    assert inclusive(rs.P, 2, 3, 2, 9) == sum(mask[2][3:10]) > 0  # the empty rectangle reads as a row: half-open pinned


def t_three_way():
    import iv_three_way as T

    r = rng(4)
    for _ in range(300):
        a = [(r.randrange(3), i) for i in range(r.randrange(0, 25))]
        got = T.three_way(list(a), key=lambda x: x[0])
        assert [k for k, _ in got] == sorted(k for k, _ in a) and sorted(got) == sorted(a)

    def advance_after_high(items, key):  # the mutant: moves past the item swapped in from the end
        lo, mid, hi = 0, 0, len(items) - 1
        while mid <= hi:
            k = key(items[mid])
            if k == 0:
                items[lo], items[mid] = items[mid], items[lo]
                lo, mid = lo + 1, mid + 1
            elif k == 2:
                items[mid], items[hi] = items[hi], items[mid]
                hi, mid = hi - 1, mid + 1
            else:
                mid += 1
        return items

    assert advance_after_high([2, 1, 0], key=lambda x: x) == [0, 1, 2] and advance_after_high(
        [1, 2, 0], key=lambda x: x) == [1, 0, 2]  # a 0 left behind a 1


def t_best_checkpoint():
    import iv_best_checkpoint as B

    def brute(s, patience, d):
        best = 0
        for i in range(1, len(s)):
            if s[i] > s[best] + d:
                best = i
            elif i - best >= patience:
                return best, i
        return best, len(s) - 1

    r = rng(5)
    for _ in range(500):
        s = [round(r.random(), 2) for _ in range(r.randrange(1, 20))]
        p, d = r.randrange(1, 5), r.choice([0.0, 0.05])
        assert B.early_stop(s, p, d) == brute(s, p, d)
    acc = [0.61, 0.70, 0.74, 0.75, 0.73, 0.75, 0.74, 0.75, 0.72, 0.70]
    assert B.early_stop(acc, 3) == (3, 6)  # a tie with the best is not progress
    assert B.early_stop(acc, 3, min_delta=0.02) == (2, 5)

    def ties_count(s, patience):  # the mutant: >= resets the counter on a tie
        best, since = 0, 0
        for i in range(1, len(s)):
            if s[i] >= s[best]:
                best, since = i, 0
            else:
                since += 1
                if since == patience:
                    return best, i
        return best, len(s) - 1

    assert ties_count(acc, 3) == (7, 9)


def t_earliest_free():
    import iv_earliest_free as E

    def brute(durations, m):
        free = [0] * m
        out = []
        for d in durations:
            w = min(range(m), key=lambda w: (free[w], w))
            free[w] += d
            out.append(free[w])
        return out

    r = rng(6)
    for _ in range(300):
        d = [r.randrange(1, 10) for _ in range(r.randrange(0, 30))]
        m = r.randrange(1, 5)
        assert E.finish_times(d, m) == brute(d, m)
    assert E.finish_times([5, 2, 2, 2, 1], 2) == [5, 2, 4, 6, 6]

    def fewest_jobs(durations, m):  # the mutant: the worker with the fewest jobs, not the earliest free
        free, n, out = [0] * m, [0] * m, []
        for d in durations:
            w = min(range(m), key=lambda w: (n[w], w))
            free[w] += d
            n[w] += 1
            out.append(free[w])
        return out

    assert max(fewest_jobs([5, 2, 2, 2, 1], 2)) == 8 > max(E.finish_times([5, 2, 2, 2, 1], 2))


def t_lca_parents():
    import iv_lca_parents as L

    r = rng(7)
    for _ in range(100):
        n = r.randrange(1, 40)
        parent = [None] + [r.randrange(i) for i in range(1, n)]

        def ancestors(x, parent=parent):
            out = []
            while x is not None:
                out.append(x)
                x = parent[x]
            return out

        for _ in range(20):
            a, b = r.randrange(n), r.randrange(n)
            anc_b = set(ancestors(b))
            assert L.lca(parent, a, b) == next(x for x in ancestors(a) if x in anc_b)
    chain = [None, 0, 1, 2, 3]  # a deep chain: one node is an ancestor of the other
    assert L.lca(chain, 4, 2) == 2 and L.lca(chain, 0, 4) == 0

    def no_levelling(parent, a, b):  # the mutant: climbs both at once without equalising depths
        while a != b:
            a = parent[a] if parent[a] is not None else a
            b = parent[b] if parent[b] is not None else b
        return a

    tree = [None, 0, 0, 1, 3]  # 4 at depth 3, 2 at depth 1: the LCA is 0
    assert L.lca(tree, 4, 2) == 0 and no_levelling(tree, 4, 1) == 0 != L.lca(tree, 4, 1)


def t_decode_ways():
    import iv_decode_ways as W

    def brute(s):
        if not s:
            return 1
        n = 0
        for k in (1, 2):
            head = s[:k]
            if len(head) == k and head[0] != "0" and 1 <= int(head) <= 26:
                n += brute(s[k:])
        return n

    r = rng(8)
    for _ in range(500):
        s = "".join(r.choice("0122367") for _ in range(r.randrange(1, 14)))
        assert W.decode_ways(s) == brute(s)
    assert [W.decode_ways(s) for s in ("226", "10", "100", "06", "2611055971756562")] == [3, 1, 0, 0, 4]

    def zero_is_a_digit(s):  # the mutant: lets 0 stand alone
        prev, cur = 1, 1
        for i in range(1, len(s)):
            two = prev if s[i - 1] == "1" or (s[i - 1] == "2" and s[i] <= "6") else 0
            prev, cur = cur, cur + two
        return cur

    assert zero_is_a_digit("100") == 2 and zero_is_a_digit("06") == 1


def t_rotated_search():
    import iv_rotated_search as S

    r = rng(9)
    for _ in range(300):
        base = sorted(r.sample(range(0, 2000, 100), r.randrange(1, 15)))
        k = r.randrange(len(base))
        steps = base[k:] + base[:k]
        for target in list(steps) + [50, 3000, -100]:
            i = S.find_step(steps, target)
            assert (i == -1 and target not in steps) or steps[i] == target
    assert S.find_step([700, 800, 100, 200], 800) == 1 and S.find_step([700, 800, 100, 200], 100) == 2
    assert S.find_step([], 5) == -1

    def strict_left(steps, target):  # the mutant: < instead of <= when testing which half is sorted
        lo, hi = 0, len(steps) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if steps[mid] == target:
                return mid
            if steps[lo] < steps[mid]:
                if steps[lo] <= target < steps[mid]:
                    hi = mid - 1
                else:
                    lo = mid + 1
            elif steps[mid] < target <= steps[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    assert strict_left([300, 100], 100) == -1  # lo == mid on two items: the wrong half is searched


def t_round_robin():
    import iv_round_robin as R

    def brute(shards):
        out, lists = [], [list(s) for s in shards]
        for k in range(max(map(len, lists), default=0)):
            out += [s[k] for s in lists if k < len(s)]
        return out

    r = rng(10)
    for _ in range(200):
        shards = [[(i, j) for j in range(r.randrange(0, 6))] for i in range(r.randrange(0, 5))]
        assert list(R.round_robin(*shards)) == brute(shards)
    reads = []

    def shard(name, n):
        for j in range(n):
            reads.append((name, j))
            yield f"{name}{j}"

    it = R.round_robin(shard("a", 3), shard("b", 1), shard("c", 2))
    assert [next(it) for _ in range(4)] == ["a0", "b0", "c0", "a1"] and len(reads) == 4  # nothing read ahead
    assert list(it) == ["c1", "a2"]

    def stop_at_first_empty(*shards):  # the mutant: zip-like, ends with the shortest shard
        for items in zip(*shards, strict=False):
            yield from items

    assert list(stop_at_first_empty([1, 2, 3], [4])) == [1, 4] != list(R.round_robin([1, 2, 3], [4]))


def t_flatten():
    import iv_flatten as F

    def brute(x):
        return [y for e in x for y in (brute(e) if isinstance(e, list) else [e])]

    r = rng(11)

    def make(depth):
        return [make(depth - 1) if depth and r.random() < 0.4 else r.randrange(9) for _ in range(r.randrange(0, 4))]

    for _ in range(300):
        x = make(4)
        assert list(F.flatten(x)) == brute(x)
    deep = [1]
    for _ in range(5000):  # deeper than Python's recursion limit
        deep = [deep]
    assert list(F.flatten(deep)) == [1]
    assert list(F.flatten([[], [[]], [2, [], [3]]])) == [2, 3]

    def recursive(x):  # the mutant: a recursive generator, which dies on deep nesting
        for e in x:
            if isinstance(e, list):
                yield from recursive(e)
            else:
                yield e

    with pytest.raises(RecursionError):
        list(recursive(deep))


def t_sparse_dot():
    import iv_sparse_dot as S

    r = rng(12)
    for _ in range(300):
        n = 50
        a = sorted((i, r.randrange(-5, 6)) for i in r.sample(range(n), r.randrange(0, 12)))
        b = sorted((i, r.randrange(-5, 6)) for i in r.sample(range(n), r.randrange(0, 12)))
        da, db = np.zeros(n), np.zeros(n)
        for i, v in a:
            da[i] = v
        for i, v in b:
            db[i] = v
        assert S.sparse_dot(a, b) == float(da @ db)
    ops = [0]

    def counted(a, b):  # the mutant: a nested loop, O(len(a) len(b)) comparisons
        total = 0.0
        for i, x in a:
            for j, y in b:
                ops[0] += 1
                total += x * y if i == j else 0
        return total

    a = [(i, 1.0) for i in range(0, 2000, 2)]
    b = [(i, 1.0) for i in range(0, 2000, 3)]
    assert counted(a, b) == S.sparse_dot(a, b) == 334.0 and ops[0] == 1000 * 667  # same value, 667,000 steps


# ---------------------------------------------------------------- two stars
def t_longest_balanced():
    import iv_longest_balanced as L

    r = rng(13)
    for _ in range(400):
        y = [r.randrange(2) for _ in range(r.randrange(0, 25))]
        s, e = L.longest_balanced(y)
        best = max((j - i for i in range(len(y) + 1) for j in range(i, len(y) + 1)
                    if 2 * sum(y[i:j]) == j - i), default=0)
        assert e - s == best and 2 * sum(y[s:e]) == e - s
    assert L.longest_balanced([1, 0, 1, 1, 0, 0]) == (0, 6)

    def last_index(labels):  # the mutant: overwrites the index of each balance with its latest one
        first, bal, best = {0: 0}, 0, (0, 0)
        for i, y in enumerate(labels, 1):
            bal += 1 if y else -1
            if bal in first and i - first[bal] > best[1] - best[0]:
                best = (first[bal], i)
            first[bal] = i
        return best

    assert last_index([1, 0, 1, 1, 0, 0]) == (2, 6)


def t_circular_start():
    import iv_circular_start as C

    def brute(g, c):
        n = len(g)
        for s in range(n):
            tank, ok = 0, True
            for k in range(n):
                i = (s + k) % n
                tank += g[i] - c[i]
                ok &= tank >= 0
            if ok:
                return s
        return -1

    r = rng(14)
    for _ in range(500):
        n = r.randrange(1, 9)
        g, c = [r.randrange(0, 6) for _ in range(n)], [r.randrange(0, 6) for _ in range(n)]
        got = C.circular_start(g, c)
        assert (got == -1) == (brute(g, c) == -1)
        if got != -1:  # any valid start; ours is the first that works after the last failure
            assert brute(g[got:] + g[:got], c[got:] + c[:got]) == 0
    assert C.circular_start([1, 2, 3, 4, 5], [3, 4, 5, 1, 2]) == 3
    assert C.circular_start([2, 3, 4], [3, 4, 3]) == -1
    ops = [0]

    def every_start(g, c):  # the mutant: tries each start in full, O(n^2)
        n = len(g)
        for s in range(n):
            tank = 0
            for k in range(n):
                ops[0] += 1
                tank += g[(s + k) % n] - c[(s + k) % n]
                if tank < 0:
                    break
            else:
                return s
        return -1

    g = [1] * 999 + [1000]
    c = [2] * 999 + [1]
    assert every_start(g, c) == C.circular_start(g, c) == 999 and ops[0] == 999 + 1000


def t_pair_pack():
    import iv_pair_pack as P

    def brute(ls, L):  # the fewest rows: a maximum matching of pairs that fit, by search on small cases
        n = len(ls)

        def best(rest):
            if not rest:
                return 0
            i, out = rest[0], 1 + best(rest[1:])
            for k in range(1, len(rest)):
                if ls[i] + ls[rest[k]] <= L:
                    out = min(out, 1 + best(rest[1:k] + rest[k + 1:]))
            return out
        return best(tuple(range(n)))

    r = rng(15)
    for _ in range(300):
        L = r.randrange(4, 20)
        ls = [r.randrange(1, L + 1) for _ in range(r.randrange(0, 8))]
        assert P.pair_pack(ls, L) == brute(ls, L)
    assert P.pair_pack([3, 5, 3, 4], 8) == 2 and P.pair_pack([8, 8, 8], 8) == 3

    def adjacent(ls, L):  # the mutant: pairs neighbours of the sorted list
        s, i, rows = sorted(ls), 0, 0
        while i < len(s):
            i += 2 if i + 1 < len(s) and s[i] + s[i + 1] <= L else 1
            rows += 1
        return rows

    assert adjacent([1, 2, 6, 7], 8) == 3 > P.pair_pack([1, 2, 6, 7], 8) == 2


def t_window_anagram():
    import iv_window_anagram as W

    r = rng(16)
    for _ in range(400):
        t = [r.randrange(4) for _ in range(r.randrange(0, 25))]
        p = [r.randrange(4) for _ in range(r.randrange(1, 5))]
        want = [i for i in range(len(t) - len(p) + 1) if Counter(t[i:i + len(p)]) == Counter(p)]
        assert W.window_anagrams(t, p) == want
    t = "the cat sat on a tac act".split()
    assert W.window_anagrams(list("cbaebabacd"), list("abc")) == [0, 6]
    assert W.window_anagrams(t, ["cat"]) == [1]

    def as_sets(tokens, pattern):  # the mutant: compares sets, so counts are ignored
        m = len(pattern)
        return [i for i in range(len(tokens) - m + 1) if set(tokens[i:i + m]) == set(pattern)]

    assert as_sets(list("aab" "abb"), list("aab")) == [0, 1, 2, 3] != W.window_anagrams(list("aababb"), list("aab"))


def t_next_perm():
    import iv_next_perm as N

    r = rng(17)
    for _ in range(100):
        a = [r.randrange(3) for _ in range(r.randrange(0, 6))]
        perms = sorted(set(itertools.permutations(a)))
        cur, seen = sorted(a), []
        while True:
            seen.append(tuple(cur))
            if not N.next_permutation(cur):
                break
        assert seen == perms and cur == sorted(a)  # every distinct order once, then back to the first
    a = [1, 3, 2]
    assert N.next_permutation(a) and a == [2, 1, 3]

    def first_larger_from_left(a):  # the mutant: swaps with the first larger element, not the rightmost
        i = len(a) - 2
        while i >= 0 and a[i] >= a[i + 1]:
            i -= 1
        if i >= 0:
            j = next(j for j in range(i + 1, len(a)) if a[j] > a[i])
            a[i], a[j] = a[j], a[i]
        a[i + 1:] = reversed(a[i + 1:])
        return i >= 0

    a = [1, 3, 2]
    first_larger_from_left(a)
    assert a == [3, 2, 1]  # skips [2, 1, 3], [2, 3, 1] and [3, 1, 2]


def t_expr_eval():
    import iv_expr_eval as E

    env = {"lr": 3e-4, "step": 120, "warmup": 400, "total": 1000}
    cases = ["lr * step / warmup", "lr * (1 - (step - warmup) / (total - warmup))", "-2 * -3 - -4",
             "10 - 4 - 3", "8 / 4 / 2", "2 * (3 + 4) * 5", "-(1 + 2) * 3", "1 - -1 - 1"]
    for c in cases:
        assert E.evaluate(c, env) == pytest.approx(eval(c, {}, dict(env)))
    r = rng(18)
    for _ in range(300):  # random expressions against Python's own parser
        def gen(d):
            if d == 0 or r.random() < 0.3:
                return str(r.randrange(1, 9))
            op = r.choice("+-*/")
            e = f"{gen(d - 1)} {op} {gen(d - 1)}"
            return f"({e})" if r.random() < 0.5 else (f"-{e}" if r.random() < 0.2 else e)
        c = gen(4)
        outcome = []
        for f in (lambda c=c: eval(c), lambda c=c: E.evaluate(c, {})):
            try:
                outcome.append(f())
            except ZeroDivisionError:
                outcome.append(None)  # both must divide by zero on the same inputs
        assert outcome[0] == outcome[1] is None or outcome[1] == pytest.approx(outcome[0]), c

    assert E.evaluate("lr * .5", {"lr": 2}) == 1.0 and E.evaluate("3e-4 * 2", {}) == pytest.approx(6e-4)
    for bad in ("3 % 2", "lr * . 5", "2 lr", "1 $ 2"):
        with pytest.raises(ValueError):
            E.evaluate(bad, {"lr": 2})
    old = patched("iv_expr_eval", 'NUM + r"|[A-Za-z_]\\w*|[-+*/()]|\\S"', 'r"\\d+\\.?\\d*|\\w+|[-+*/()]"',
                  [("    (value,) = nums", "    value = nums[0]")])  # the mutant: findall skips what it cannot read
    assert old.evaluate("lr * .5", {"lr": 2}) == 10.0 and old.evaluate("3 % 2", {}) == 3.0  # wrong, silently
    mut = patched("iv_expr_eval", ">= PREC[op]", "> PREC[op]")  # the mutant: pops only on higher precedence
    assert mut.evaluate("10 - 4 - 3", {}) == 9.0 != E.evaluate("10 - 4 - 3", {}) == 3.0


def t_decode_nested():
    import iv_decode_nested as D

    r = rng(19)

    def gen(d):
        out, want = [], []
        for _ in range(r.randrange(1, 4)):
            if d and r.random() < 0.4:
                k = r.randrange(1, 12)
                s, w = gen(d - 1)
                out.append(f"{k}[{s}]")
                want.append(w * k)
            else:
                ch = r.choice("abc")
                out.append(ch)
                want.append(ch)
        return "".join(out), "".join(want)

    for _ in range(400):
        s, w = gen(3)
        assert D.decode(s) == w
    assert D.decode("3[ab]2[c]") == "abababcc" and D.decode("2[a2[b]]") == "abbabb" and D.decode("10[x]") == "x" * 10
    import time

    many = "1[a]" * 20_000  # sibling groups: the mutant copies the decoded prefix at every ]
    mut = patched("iv_decode_nested", "            outer.extend(cur * times)  # in place: the outer text is not copied again\n"
                  "            cur = outer\n", "            cur = outer + cur * times\n")
    took = []
    for f in (D.decode, mut.decode):
        t0 = time.perf_counter()
        assert f(many) == "a" * 20_000
        took.append(time.perf_counter() - t0)
    assert took[1] > 10 * took[0]  # 200 million copies against 20 thousand

    def one_level(s):  # the mutant: the count and text before a bracket are not saved
        out, cur, k = [], [], 0
        for ch in s:
            if ch.isdigit():
                k = 10 * k + int(ch)
            elif ch == "[":
                cur = []
            elif ch == "]":
                out += cur * k
                cur, k = [], 0
            else:
                (cur if k else out).append(ch)
        return "".join(out)

    assert one_level("3[ab]2[c]") == "abababcc" and one_level("2[a2[b]]") == "b" * 22  # the a lost, the counts glued


def t_cooldown():
    import iv_cooldown as C

    def brute(jobs, n):  # simulate: each slot runs the most-remaining available type, else idles
        left, last, t = Counter(jobs), {}, 0
        while sum(left.values()):
            ready = [k for k in left if left[k] and t - last.get(k, -10 ** 9) > n]
            if ready:
                k = max(ready, key=lambda k: (left[k], k))
                left[k] -= 1
                last[k] = t
            t += 1
        return t

    r = rng(20)
    for _ in range(400):
        jobs = [r.choice("ABCDE"[:r.randrange(1, 6)]) for _ in range(r.randrange(0, 14))]
        n = r.randrange(0, 4)
        assert C.schedule_length(jobs, n) == brute(jobs, n)
    assert C.schedule_length(list("AAABBB"), 2) == 8 and C.schedule_length(list("AAABBBCCDE"), 2) == 10

    def no_ties(jobs, n):  # the mutant: forgets the other types tied at the maximum count
        f = max(Counter(jobs).values())
        return max(len(jobs), (f - 1) * (n + 1) + 1)

    assert no_ties(list("AAABBB"), 2) == 7


def t_no_adjacent():
    import iv_no_adjacent as N

    def possible(tokens):
        return not tokens or max(Counter(tokens).values()) <= (len(tokens) + 1) // 2

    r = rng(21)
    for _ in range(500):
        t = [r.choice("abcd"[:r.randrange(1, 5)]) for _ in range(r.randrange(0, 12))]
        got = N.no_adjacent(t)
        assert (got is not None) == possible(t)
        if got is not None:
            assert Counter(got) == Counter(t) and all(x != y for x, y in itertools.pairwise(got))
    assert N.no_adjacent(list("aab")) == list("aba") and N.no_adjacent(list("aaab")) is None

    def never_hold(tokens):  # the mutant: always takes the most frequent, even if it was just used
        left, out = Counter(tokens), []
        while sum(left.values()):
            t = max(left, key=lambda k: (left[k], -ord(k)))  # ties to the smaller token
            out.append(t)
            left[t] -= 1
        return out

    got = never_hold(list("aab"))
    assert got == list("aab") and got[0] == got[1]


def t_serialize_tree():
    import iv_serialize_tree as S

    r = rng(22)

    def make(d):
        if d == 0 or r.random() < 0.25:
            return None
        return S.Node(r.randrange(-50, 50), make(d - 1), make(d - 1))

    def same(a, b):
        return (a is None and b is None) or (a is not None and b is not None and a.val == b.val
                                             and same(a.left, b.left) and same(a.right, b.right))

    for _ in range(300):
        t = make(6)
        assert same(S.deserialize(S.serialize(t)), t)
    assert S.serialize(S.Node(1, S.Node(2), None)) == "1 2 # # #"
    a, b = S.Node(1, S.Node(2)), S.Node(1, None, S.Node(2))  # same values, mirror shapes

    def no_markers(root):  # the mutant: preorder of the values only
        return [] if root is None else [root.val] + no_markers(root.left) + no_markers(root.right)

    assert no_markers(a) == no_markers(b) == [1, 2] and S.serialize(a) != S.serialize(b)


def t_tree_diameter():
    import iv_tree_diameter as T

    r = rng(23)
    for _ in range(200):
        n = r.randrange(1, 30)
        adj = {0: []}
        for v in range(1, n):
            u = r.randrange(v)
            adj.setdefault(v, []).append(u)
            adj[u].append(v)
        brute = max(T.farthest(adj, s)[1] for s in adj)  # a BFS from every node
        assert T.diameter(adj) == brute
    path_plus = {0: [1], 1: [0, 2], 2: [1, 3, 4], 3: [2], 4: [2, 5], 5: [4]}
    assert T.diameter(path_plus) == 4

    def from_zero(adj):  # the mutant: one BFS, from node 0
        return T.farthest(adj, 0)[1]

    spider = {0: [1], 1: [0, 2, 4], 2: [1, 3], 3: [2], 4: [1, 5], 5: [4]}
    assert from_zero(spider) == 3 < T.diameter(spider) == 4


def t_critical_path():
    import iv_critical_path as C

    r = rng(24)
    for _ in range(200):
        n = r.randrange(1, 12)
        dur = {f"j{i}": r.randrange(1, 9) for i in range(n)}
        deps = [(f"j{a}", f"j{b}") for a in range(n) for b in range(a + 1, n) if r.random() < 0.25]
        got = C.earliest_finish(dur, deps)
        for j in dur:  # the recurrence, checked directly
            pre = [got[a] for a, b in deps if b == j]
            assert got[j] == max(pre, default=0) + dur[j]
    dur = {"tok": 3, "shard": 2, "train": 10, "eval": 2, "export": 1}
    deps = [("tok", "shard"), ("shard", "train"), ("train", "eval"), ("train", "export")]
    assert C.earliest_finish(dur, deps) == {"tok": 3, "shard": 5, "train": 15, "eval": 17, "export": 16}
    with pytest.raises(ValueError):
        C.earliest_finish({"a": 1, "b": 1}, [("a", "b"), ("b", "a")])

    def by_durations(duration, deps):  # the mutant: a job starts after its longest prerequisite's duration
        out = {}
        for j in duration:
            out[j] = max((duration[a] for a, b in deps if b == j), default=0) + duration[j]
        return out

    assert by_durations(dur, deps)["eval"] == 12 != 17


def t_bipartite():
    import iv_bipartite as B

    r = rng(25)
    for _ in range(300):
        n = r.randrange(1, 9)
        edges = [(a, b) for a in range(n) for b in range(a + 1, n) if r.random() < 0.25]
        got = B.two_colour(n, edges)
        exists = any(all(c[a] != c[b] for a, b in edges) for c in itertools.product((0, 1), repeat=n))
        assert (got is not None) == exists and (got is None or all(got[a] != got[b] for a, b in edges))

    def first_component(n, conflicts):  # the mutant: one BFS from job 0, others left uncoloured and unchecked
        colour = [None] * n
        colour[0] = 0
        adj = [[] for _ in range(n)]
        for a, b in conflicts:
            adj[a].append(b)
            adj[b].append(a)
        todo = [0]
        while todo:
            u = todo.pop()
            for v in adj[u]:
                if colour[v] is None:
                    colour[v] = 1 - colour[u]
                    todo.append(v)
                elif colour[v] == colour[u]:
                    return None
        return colour

    triangle_apart = [(0, 1), (2, 3), (3, 4), (4, 2)]  # job 0's component is fine, the triangle is not
    assert first_component(5, triangle_apart) is not None and B.two_colour(5, triangle_apart) is None


def t_kruskal():
    import iv_kruskal as K

    r = rng(26)
    for _ in range(150):
        n = r.randrange(1, 7)
        links = [(r.randrange(1, 20), a, b) for a in range(n) for b in range(a + 1, n) if r.random() < 0.6]
        got = K.min_cabling(n, links)
        best = None
        for sub in itertools.combinations(links, n - 1):  # every set of n - 1 links that joins everything
            seen, frontier = {0}, [0]
            while frontier:
                u = frontier.pop()
                for _, a, b in sub:
                    for x, y in ((a, b), (b, a)):
                        if x == u and y not in seen:
                            seen.add(y)
                            frontier.append(y)
            if len(seen) == n:
                best = min(best or 10 ** 9, sum(c for c, _, _ in sub))
        assert (got is None) == (best is None) and (got is None or got[0] == best)

    def no_cycle_check(n, links):  # the mutant: the n - 1 cheapest links, cycles or not
        chosen = sorted(links)[:n - 1]
        return sum(c for c, _, _ in chosen)

    links = [(1, 0, 1), (1, 1, 2), (1, 0, 2), (5, 2, 3)]
    assert no_cycle_check(4, links) == 3 and K.min_cabling(4, links)[0] == 7  # the triangle left rack 3 out


def t_lcs_diff():
    import iv_lcs_diff as L

    def lcs_len(a, b):
        return max((k for k in range(min(len(a), len(b)), -1, -1)
                    for sub in itertools.combinations(a, k) if is_subseq(sub, b)), default=0)

    def is_subseq(s, t):
        it = iter(t)
        return all(x in it for x in s)

    r = rng(27)
    for _ in range(200):
        a = [r.choice("xyz") for _ in range(r.randrange(0, 7))]
        b = [r.choice("xyz") for _ in range(r.randrange(0, 7))]
        d = L.lcs_diff(a, b)
        assert [x for op, x in d if op != "+"] == a and [x for op, x in d if op != "-"] == b  # a valid diff
        assert sum(op == " " for op, _ in d) == lcs_len(a, b)  # and a shortest one
    old = ["lr: 3e-4", "batch: 256", "steps: 1000", "seed: 0"]
    new = ["lr: 3e-4", "warmup: 100", "batch: 256", "seed: 1"]
    assert [op for op, _ in L.lcs_diff(old, new)] == [" ", "+", " ", "-", "-", "+"]

    def greedy(a, b):  # the mutant: keeps the first match it finds, never looks ahead
        out, j = [], 0
        for x in a:
            k = b.index(x, j) if x in b[j:] else None
            if k is None:
                out.append(("-", x))
            else:
                out += [("+", y) for y in b[j:k]] + [(" ", x)]
                j = k + 1
        return out + [("+", y) for y in b[j:]]

    a, b = list("xyyy"), list("yyyx")
    assert sum(op == " " for op, _ in greedy(a, b)) == 1 < sum(op == " " for op, _ in L.lcs_diff(a, b)) == 3


def t_min_pieces():
    import iv_min_pieces as M

    def brute(text, vocab):
        if not text:
            return 0
        opts = [brute(text[len(w):], vocab) for w in vocab if text.startswith(w)]
        opts = [o for o in opts if o is not None]
        return 1 + min(opts) if opts else None

    r = rng(28)
    for _ in range(300):
        vocab = {"".join(r.choice("ab") for _ in range(r.randrange(1, 4))) for _ in range(r.randrange(1, 6))}
        text = "".join(r.choice("ab") for _ in range(r.randrange(0, 10)))
        got, want = M.min_pieces(text, vocab), brute(text, vocab)
        assert (got is None) == (want is None) and (got is None or ("".join(got) == text and len(got) == want))
    vocab = {"un", "unbelie", "believ", "able", "be", "lie", "vable", "liev"}
    assert M.min_pieces("unbelievable", vocab) == ["unbelie", "vable"]

    def longest_first(text, vocab):  # the mutant: greedy longest match, as a naive tokenizer does
        out, i = [], 0
        while i < len(text):
            w = max((w for w in vocab if text.startswith(w, i)), key=len, default=None)
            if w is None:
                return None
            out.append(w)
            i += len(w)
        return out

    assert longest_first("abcd", {"abc", "ab", "cd"}) is None and M.min_pieces("abcd", {"abc", "ab", "cd"}) == ["ab", "cd"]


def t_subset_split():
    import iv_subset_split as S

    r = rng(29)
    for _ in range(300):
        c = [r.randrange(1, 30) for _ in range(r.randrange(0, 10))]
        brute = min(max(sum(s), sum(c) - sum(s)) for k in range(len(c) + 1) for s in itertools.combinations(c, k))
        assert S.best_split(c) == brute
    assert S.best_split([3, 1, 1, 2, 2, 1]) == 5

    def largest_first(costs):  # the mutant: each layer to the lighter device, largest first
        a = b = 0
        for c in sorted(costs, reverse=True):
            a, b = (a + c, b) if a <= b else (a, b + c)
        return max(a, b)

    assert largest_first([3, 3, 2, 2, 2]) == 7 > S.best_split([3, 3, 2, 2, 2]) == 6


def t_knapsack_evals():
    import iv_knapsack_evals as K

    r = rng(30)
    for _ in range(300):
        suites = [(f"s{i}", r.randrange(1, 8), r.randrange(1, 20)) for i in range(r.randrange(0, 8))]
        budget = r.randrange(0, 20)
        value, chosen = K.choose_evals(suites, budget)
        best = max((sum(v for _, _, v in sub) for k in range(len(suites) + 1)
                    for sub in itertools.combinations(suites, k) if sum(h for _, h, _ in sub) <= budget), default=0)
        by_name = {s[0]: s for s in suites}
        assert value == best == sum(by_name[n][2] for n in chosen) and sum(by_name[n][1] for n in chosen) <= budget
    suites = [("long-context", 4, 9), ("math", 3, 6), ("code", 3, 6), ("safety", 2, 1)]
    assert K.choose_evals(suites, 6) == (12, ["math", "code"])

    def by_ratio(suites, budget):  # the mutant: value per GPU-hour, best first
        total = 0
        for _, h, v in sorted(suites, key=lambda s: -s[2] / s[1]):
            if h <= budget:
                budget, total = budget - h, total + v
        return total

    assert by_ratio(suites, 6) == 10 < 12  # long-context first, then only safety fits


def t_throughput_search():
    import iv_throughput_search as T

    def brute(shards, hours):
        return next(rate for rate in itertools.count(1) if sum(-(-s // rate) for s in shards) <= hours)

    r = rng(31)
    for _ in range(300):
        shards = [r.randrange(1, 60) for _ in range(r.randrange(1, 8))]
        hours = r.randrange(len(shards), 3 * len(shards) + 5)
        assert T.min_rate(shards, hours) == brute(shards, hours)
    assert T.min_rate([30, 11, 23, 4, 20], 6) == 23 and T.min_rate([3, 6, 7, 11], 8) == 4
    with pytest.raises(ValueError):
        T.min_rate([5, 5, 5], 2)
    mut = patched("iv_throughput_search", "-(-s // rate)", "s // rate")  # the mutant: hours rounded down
    assert mut.min_rate([3, 6, 7, 11], 8) == 3 != 4  # 3 per hour needs 1 + 2 + 3 + 4 = 10 hours, not 8


def t_nearly_sorted():
    import iv_nearly_sorted as N

    r = rng(32)
    for _ in range(300):
        n, k = r.randrange(0, 40), r.randrange(0, 5)
        a = list(range(n))
        for i in range(n):  # a random shuffle that moves nothing more than k places
            j = min(n - 1, i + r.randrange(0, k + 1))
            a[i], a[j] = a[j], a[i]
        if all(abs(a.index(x) - x) <= k for x in a):
            assert list(N.sort_nearly(a, k)) == sorted(a)
    mut = patched("iv_nearly_sorted", "heapq.heappushpop(heap, x)", "heapq.heapreplace(heap, x)")  # pop, then push
    assert list(N.sort_nearly([1, 2, 0], 2)) == [0, 1, 2] and list(mut.sort_nearly([1, 2, 0], 2)) == [1, 0, 2]


def t_weighted_median():
    import iv_weighted_median as W

    r = rng(33)
    for _ in range(400):
        v = [r.randrange(0, 50) for _ in range(r.randrange(1, 10))]
        w = [r.randrange(1, 6) for _ in v]
        got = W.weighted_median(v, w)
        cost = [sum(wi * abs(vi - x) for vi, wi in zip(v, w, strict=True)) for x in range(51)]
        assert cost[got] == min(cost)  # it minimises the weighted absolute deviation
    latency, requests = [12, 15, 40, 300], [50, 30, 15, 5]
    assert W.weighted_median(latency, requests) == 12 and np.median(latency) == 27.5
    with pytest.raises(ValueError):
        W.weighted_median([], [])


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def t_ttl_cache():
    import iv_ttl_cache as T

    class Reference:  # the rules, written as plainly as possible
        def __init__(self, cap, ttl, clock):
            self.cap, self.ttl, self.clock, self.d = cap, ttl, clock, {}

        def get(self, k):
            e = self.d.get(k)
            if e is None or e[0] <= self.clock():
                self.d.pop(k, None)
                return None
            return e[1]

        def set(self, k, v):
            if k not in self.d and len(self.d) >= self.cap:
                del self.d[min(self.d, key=lambda x: (self.d[x][0], x))]
            self.d[k] = (self.clock() + self.ttl, v)

    r = rng(34)
    for _ in range(100):
        clock = Clock()
        cap, ttl = r.randrange(1, 4), r.choice([2.0, 5.0])
        ours, ref = T.TTLCache(cap, ttl, clock), Reference(cap, ttl, clock)
        for _ in range(60):
            clock.t += r.choice([0, 0.5, 1, 3])
            k = r.randrange(5)
            if r.random() < 0.5:
                ours.set(k, clock.t)
                ref.set(k, clock.t)
            else:
                assert ours.get(k) == ref.get(k)
    clock = Clock()
    c = T.TTLCache(2, 10, clock)
    c.set("a", 1)
    clock.t = 5
    c.set("b", 2)  # expires at 15
    clock.t = 6
    c.set("a", 3)  # refreshed: a now expires at 16, after b; its old heap row is stale
    c.set("c", 4)  # full: b, expiring soonest, goes
    assert (c.get("a"), c.get("b"), c.get("c")) == (3, None, 4)
    clock.t = 16
    assert c.get("a") is None and c.get("c") is None
    mut = patched("iv_ttl_cache", "if e is None or e[0] <= self.clock():", "if e is None:")  # no expiry check
    m = mut.TTLCache(2, 10, clock)
    m.set("x", 1)
    clock.t = 100
    assert m.get("x") == 1  # a value long expired is served


def t_range_module():
    import iv_range_module as R

    r = rng(35)
    for _ in range(200):
        store, cells = R.RangeStore(), set()
        for _ in range(30):
            lo = r.randrange(0, 30)
            hi = lo + r.randrange(1, 8)
            op = r.choice(["add", "remove", "covers"])
            if op == "add":
                store.add(lo, hi)
                cells |= set(range(lo, hi))
            elif op == "remove":
                store.remove(lo, hi)
                cells -= set(range(lo, hi))
            else:
                assert store.covers(lo, hi) == (set(range(lo, hi)) <= cells)
            runs = store.ranges()  # disjoint, sorted, and never touching
            assert {x for a, b in runs for x in range(a, b)} == cells
            assert all(b1 < a2 for (_, b1), (a2, _) in itertools.pairwise(runs))
    s = R.RangeStore()
    s.add(0, 5)
    s.add(5, 10)
    s.remove(3, 4)
    assert s.ranges() == [(0, 3), (4, 10)] and s.covers(4, 10) and not s.covers(2, 5)
    mut = patched("iv_range_module", "i, j = bisect.bisect_left(self.b, lo), bisect.bisect_right(self.b, hi)\n"
                  "        self.b[i:j] = ([lo] if i % 2 == 0", "i, j = bisect.bisect_right(self.b, lo), bisect.bisect_left"
                  "(self.b, hi)\n        self.b[i:j] = ([lo] if i % 2 == 0")  # the mutant: touching ranges stay apart
    m = mut.RangeStore()
    m.add(0, 5)
    m.add(5, 10)
    assert m.ranges() == [(0, 5), (5, 10)] and not m.covers(3, 7)  # and a query across the seam fails


def t_shingles():
    import iv_shingles as S

    def brute(tokens, k):
        return {tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}

    r = rng(36)
    for _ in range(300):
        a = [r.randrange(6) for _ in range(r.randrange(0, 40))]
        b = a[:] if r.random() < 0.5 else [r.randrange(6) for _ in range(r.randrange(0, 40))]
        for i in range(len(b)):
            if r.random() < 0.1:
                b[i] = r.randrange(6)
        sa, sb = brute(a, 5), brute(b, 5)
        want = len(sa & sb) / len(sa | sb) if sa | sb else 1.0
        assert S.jaccard(a, b) == want and len(S.shingles(a, 5)) == len(sa)  # no collision in these
    doc = list(range(100))
    edited = doc[:50] + [999] + doc[51:]  # one token changed: 5 of the 96 shingles differ
    assert S.jaccard(doc, edited) == 91 / 101
    assert S.jaccard(doc, [999] + doc[1:]) == 95 / 97  # at the very end only one shingle changes
    mut = patched("iv_shingles", "pow(B, k - 1, M)", "pow(B, k, M)")  # the mutant: the outgoing weight one power too high
    fresh = {S.shingles(doc[i:i + 5], 5).pop() for i in range(96)}  # every window hashed on its own
    assert S.shingles(doc, 5) == fresh and len(mut.shingles(doc, 5) & fresh) == 2  # the first window, and the next (its outgoing id is 0)
    assert S.jaccard(doc, doc[3:]) == 93 / 96 and mut.jaccard(doc, doc[3:]) == 0.0  # the same text at another offset


# ---------------------------------------------------------------- three stars
def t_smallest_subseq():
    import iv_smallest_subseq as S

    r = rng(37)
    for _ in range(300):
        t = [r.randrange(5) for _ in range(r.randrange(0, 10))]
        k = r.randrange(0, len(t) + 1)
        brute = min(list(c) for c in itertools.combinations(t, len(t) - k))
        assert S.drop_k(t, k) == brute
    assert S.drop_k([1, 4, 3, 2, 2, 1, 9], 3) == [1, 2, 1, 9] and S.drop_k([1, 2, 3, 4], 2) == [1, 2]

    def no_tail_trim(tokens, k):  # the mutant: forgets the deletions left when the input ends rising
        stack = []
        for t in tokens:
            while k and stack and stack[-1] > t:
                stack.pop()
                k -= 1
            stack.append(t)
        return stack

    assert no_tail_trim([1, 2, 3, 4], 2) == [1, 2, 3, 4]  # nothing deleted at all


def t_smallest_range():
    import iv_smallest_range as S

    r = rng(38)
    for _ in range(300):
        lists = [sorted(r.sample(range(40), r.randrange(1, 6))) for _ in range(r.randrange(1, 5))]
        lo, hi = S.smallest_range(lists)
        assert all(any(lo <= x <= hi for x in lst) for lst in lists)
        vals = sorted({x for lst in lists for x in lst})
        best = min(b - a for a in vals for b in vals if b >= a and all(any(a <= x <= b for x in lst) for lst in lists))
        assert hi - lo == best
    assert S.smallest_range([[4, 10, 15, 24, 26], [0, 9, 12, 20], [5, 18, 22, 30]]) == (20, 24)

    def advance_max(lists):  # the mutant: advances the list holding the maximum
        idx = [0] * len(lists)
        best = None
        while True:
            vals = [lst[i] for lst, i in zip(lists, idx, strict=True)]
            lo, hi = min(vals), max(vals)
            if best is None or hi - lo < best[1] - best[0]:
                best = (lo, hi)
            j = vals.index(hi)
            if idx[j] + 1 == len(lists[j]):
                return best
            idx[j] += 1

    assert advance_max([[4, 10, 15, 24, 26], [0, 9, 12, 20], [5, 18, 22, 30]]) == (0, 5)  # valid, but 5 wide, not 4


def t_leaderboard():
    import iv_leaderboard as L

    r = rng(39)
    board, scores = L.Leaderboard(), {}
    for _ in range(3000):
        i, s = r.randrange(40), r.randrange(100)
        board.set(i, s)
        scores[i] = s
        if r.random() < 0.2:
            k = r.randrange(1, 8)
            want = sorted(((sc, i) for i, sc in scores.items()), key=lambda x: (-x[0], x[1]))[:k]
            assert board.top(k) == want
    assert len(board.heap) <= 2 * len(scores) + 17  # garbage stays bounded
    b = L.Leaderboard()
    b.set("a", 90)
    b.set("b", 80)
    b.set("a", 10)  # a falls: its old row is stale
    assert b.top(2) == [(80, "b"), (10, "a")]
    mut = patched("iv_leaderboard", "if self.score.get(i) == -neg and i not in seen:", "if i not in seen:")
    m = mut.Leaderboard()
    m.set("a", 90)
    m.set("b", 80)
    m.set("a", 10)
    assert m.top(2) == [(90, "a"), (80, "b")]  # the stale 90 is reported


def t_scc():
    import iv_scc as S

    r = rng(40)
    for _ in range(200):
        n = r.randrange(1, 10)
        edges = [(a, b) for a in range(n) for b in range(n) if r.random() < 0.15]
        reach = [[a == b for b in range(n)] for a in range(n)]
        for a, b in edges:
            reach[a][b] = True
        for k in range(n):  # Floyd-Warshall closure
            for a in range(n):
                for b in range(n):
                    reach[a][b] |= reach[a][k] and reach[k][b]
        groups = {tuple(sorted(b for b in range(n) if reach[a][b] and reach[b][a])) for a in range(n)}
        loops = {a for a, b in edges if a == b}
        want = sorted(list(g) for g in groups if len(g) > 1 or g[0] in loops)
        assert S.cyclic_groups(n, edges) == want
    deep = [(i, i + 1) for i in range(5000)] + [(5000, 0)]  # one cycle through 5001 jobs: no recursion
    assert S.cyclic_groups(5001, deep) == [list(range(5001))]
    mut = patched("iv_scc", "for s in reversed(order):", "for s in order:")  # the mutant: the wrong finish order
    assert S.cyclic_groups(3, [(0, 1), (1, 0), (1, 2)]) == [[0, 1]]
    assert mut.cyclic_groups(3, [(0, 1), (1, 0), (1, 2)]) == [[0, 1, 2]]  # job 2 is swept into the cycle


def t_zero_one_bfs():
    import iv_zero_one_bfs as Z

    def dijkstra(n, links, src):
        adj = [[] for _ in range(n)]
        for a, b, w in links:
            adj[a].append((b, w))
            adj[b].append((a, w))
        dist, heap = [None] * n, [(0, src)]
        while heap:
            d, u = heapq.heappop(heap)
            if dist[u] is not None:
                continue
            dist[u] = d
            for v, w in adj[u]:
                if dist[v] is None:
                    heapq.heappush(heap, (d + w, v))
        return dist

    r = rng(41)
    for _ in range(300):
        n = r.randrange(1, 15)
        links = [(a, b, r.randrange(2)) for a in range(n) for b in range(a + 1, n) if r.random() < 0.3]
        assert Z.cheapest_hops(n, links, 0) == dijkstra(n, links, 0)

    def plain_bfs(n, links, src):  # the mutant: counts links, ignoring which are free
        return dijkstra(n, [(a, b, 1) for a, b, _ in links], src)

    links = [(0, 1, 1), (0, 2, 0), (2, 3, 0), (3, 1, 0)]
    assert plain_bfs(4, links, 0)[1] == 1 and Z.cheapest_hops(4, links, 0)[1] == 0


def t_k_hops():
    import iv_k_hops as K

    r = rng(42)
    for _ in range(300):
        n = r.randrange(2, 7)
        links = [(a, b, r.randrange(1, 10)) for a in range(n) for b in range(n) if a != b and r.random() < 0.4]
        k = r.randrange(1, 4)
        best = None
        for length in range(1, k + 1):  # every walk of at most k links
            for path in itertools.product(range(n), repeat=length - 1):
                nodes = [0, *path, n - 1]
                cost = 0
                for a, b in itertools.pairwise(nodes):
                    c = min((c for x, y, c in links if (x, y) == (a, b)), default=None)
                    if c is None:
                        break
                    cost += c
                else:
                    best = cost if best is None else min(best, cost)
        assert K.cheapest_within(n, links, 0, n - 1, k) == best
    mut = patched("iv_k_hops", "prev = cost[:]", "prev = cost")  # the mutant: updates in place
    links = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, 10)]
    assert K.cheapest_within(4, links, 0, 3, 1) == 10 and mut.cheapest_within(4, links, 0, 3, 1) == 3


def t_matrix_chain():
    import iv_matrix_chain as M

    def brute(dims, i, j):
        if j - i == 1:
            return 0
        return min(brute(dims, i, k) + brute(dims, k, j) + dims[i] * dims[k] * dims[j] for k in range(i + 1, j))

    r = rng(43)
    for _ in range(150):
        dims = [r.randrange(1, 30) for _ in range(r.randrange(2, 8))]
        cost, expr = M.chain_order(dims)
        assert cost == brute(dims, 0, len(dims) - 1) and expr.count("A") == len(dims) - 1
    # activations (B*T x d) times W1 (d x 4d) times W2 (4d x d) times a vector (d x 1)
    dims = [4096, 512, 2048, 512, 1]
    cost, expr = M.chain_order(dims)
    left_to_right = 4096 * 512 * 2048 + 4096 * 2048 * 512 + 4096 * 512 * 1
    assert expr == "(A0 (A1 (A2 A3)))" and cost == 2048 * 512 + 512 * 2048 + 4096 * 512 and left_to_right // cost == 2048


def t_viterbi():
    import iv_viterbi as V

    r = np.random.default_rng(44)
    for _ in range(100):
        S_, O_, T_ = int(r.integers(1, 4)), int(r.integers(1, 4)), int(r.integers(1, 6))
        start = np.log(r.dirichlet(np.ones(S_)))
        trans = np.log(r.dirichlet(np.ones(S_), size=S_))
        emit = np.log(r.dirichlet(np.ones(O_), size=S_))
        obs = [int(x) for x in r.integers(0, O_, T_)]
        path, score = V.viterbi(start, trans, emit, obs)

        def logp(p, obs=obs, start=start, trans=trans, emit=emit):
            return start[p[0]] + sum(trans[a, b] for a, b in itertools.pairwise(p)) + sum(
                emit[s, o] for s, o in zip(p, obs, strict=True))

        best = max(itertools.product(range(S_), repeat=T_), key=logp)
        assert score == pytest.approx(logp(best)) and logp(path) == pytest.approx(score)
    start = np.log([0.6, 0.4])
    trans = np.log([[0.9, 0.1], [0.1, 0.9]])  # sticky states
    emit = np.log([[0.8, 0.2], [0.3, 0.7]])
    obs = [0, 1, 0, 0]
    path, _ = V.viterbi(start, trans, emit, obs)
    greedy = [int(np.argmax(emit[:, o])) for o in obs]  # the mutant: the best state per step, alone
    assert path == [0, 0, 0, 0] and greedy == [0, 1, 0, 0]


def t_distinct_subseq():
    import iv_distinct_subseq as D

    r = rng(45)
    for _ in range(300):
        t = [r.choice("ab") for _ in range(r.randrange(0, 10))]
        p = [r.choice("ab") for _ in range(r.randrange(0, 4))]
        brute = sum(list(c) == p for c in itertools.combinations(t, len(p)))
        assert D.count_subsequences(t, p) == brute
    assert D.count_subsequences("rabbbit", "rabbit") == 3 and D.count_subsequences("aaa", "") == 1
    mut = patched("iv_distinct_subseq", "for j in range(len(pattern), 0, -1):", "for j in range(1, len(pattern) + 1):")
    assert mut.count_subsequences("a", "aa") == 1 != 0  # one token used twice


def t_replicas_spread():
    import iv_replicas_spread as R

    r = rng(46)
    for _ in range(300):
        pos = r.sample(range(60), r.randrange(2, 9))
        k = r.randrange(2, len(pos) + 1)
        brute = max(min(b - a for a, b in itertools.pairwise(sorted(c))) for c in itertools.combinations(pos, k))
        assert R.max_min_gap(pos, k) == brute
    assert R.max_min_gap([1, 2, 8, 4, 9], 3) == 3
    mut = patched("iv_replicas_spread", "mid = (lo + hi + 1) // 2", "mid = (lo + hi) // 2")
    import signal

    def alarm(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(2)
    try:
        with pytest.raises(TimeoutError):  # rounding down: lo = mid never moves, the loop never ends
            mut.max_min_gap([1, 2, 8, 4, 9], 3)
    finally:
        signal.alarm(0)


def t_kth_sorted_matrix():
    import iv_kth_sorted_matrix as K

    r = rng(47)
    for _ in range(200):
        n = r.randrange(1, 7)
        M = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                M[i][j] = max(M[i - 1][j] if i else 0, M[i][j - 1] if j else 0) + r.randrange(0, 4)
        flat = sorted(x for row in M for x in row)
        for k in range(1, n * n + 1):
            assert K.kth_smallest(M, k) == flat[k - 1]
    mut = patched("iv_kth_sorted_matrix", "while j >= 0 and M[i][j] > v:", "while j >= 0 and M[i][j] >= v:")
    M = [[1, 5, 9], [10, 11, 13], [12, 13, 15]]
    assert K.kth_smallest(M, 8) == 13 and mut.kth_smallest(M, 8) == 14  # counts strictly below: not in the matrix


def t_clock_cache():
    import iv_clock_cache as C

    def reference(capacity, keys):  # CLOCK written as a list of [key, bit] walked by an index
        slots, hand, misses = [], 0, 0
        for k in keys:
            hit = next((s for s in slots if s[0] == k), None)
            if hit:
                hit[1] = True
                continue
            misses += 1
            if len(slots) < capacity:
                slots.append([k, False])
                continue
            while slots[hand][1]:
                slots[hand][1] = False
                hand = (hand + 1) % capacity
            slots[hand] = [k, False]
            hand = (hand + 1) % capacity
        return misses

    r = rng(48)
    for _ in range(200):
        cap = r.randrange(1, 6)
        keys = [r.randrange(10) for _ in range(80)]
        c = C.ClockCache(cap, load=lambda k: k * k)
        assert [c.get(k) for k in keys] == [k * k for k in keys] and c.misses == reference(cap, keys)
        assert len(c.where) <= cap
    hot = [0, 1, 0, 2, 0, 3, 0, 4, 0, 5] * 20  # key 0 is hot, the others pass once each round
    c = C.ClockCache(2, load=str)
    for k in hot:
        c.get(k)
    mut = patched("iv_clock_cache", "            self.ref[self.where[key]] = True\n", "")  # hits never set the bit
    m = mut.ClockCache(2, load=str)
    for k in hot:
        m.get(k)
    assert c.misses == 101 and m.misses == 150  # the bit keeps 0 resident; without it, 0 misses every other round


def t_autocomplete():
    import iv_autocomplete as A

    r = rng(49)
    words = ["".join(r.choice("abc") for _ in range(r.randrange(1, 5))) for _ in range(40)]
    ac, counts = A.Autocomplete(keep=3), Counter()
    for _ in range(500):
        w = r.choice(words)
        ac.add(w)
        counts[w] += 1
        p = w[:r.randrange(1, len(w) + 1)]
        want = sorted((q for q in counts if q.startswith(p)), key=lambda q: (-counts[q], q))[:3]
        assert ac.suggest(p) == want
    top3 = sorted(counts, key=lambda q: (-counts[q], q))[:3]
    assert ac.suggest("zz") == [] and ac.suggest("") == top3  # every query has the empty prefix
    mut0 = patched("iv_autocomplete", "[None, *query]", "query")  # the mutant: no list at the root
    m0 = mut0.Autocomplete()
    m0.add("ab")
    g0 = A.Autocomplete()
    g0.add("ab")
    assert m0.suggest("") == [] and g0.suggest("") == ["ab"]
    b = A.Autocomplete()
    for q, n in (("loss spike", 5), ("loss curve", 3), ("lora rank", 4), ("loss scale", 3), ("log probs", 1)):
        b.add(q, n)
    assert b.suggest("lo") == ["loss spike", "lora rank", "loss curve"] and b.suggest("loss s") == ["loss spike", "loss scale"]
    mut2 = patched("iv_autocomplete", "            top.sort(key=lambda q: (-self.count[q], q))\n", "")  # never re-ranked
    m2 = mut2.Autocomplete(keep=1)
    m2.add("aa")
    m2.add("ab", 5)
    good = A.Autocomplete(keep=1)
    good.add("aa")
    good.add("ab", 5)
    assert m2.suggest("a") == ["aa"] and good.suggest("a") == ["ab"]  # a later, more frequent query never enters


def t_consistent_hash():
    import iv_consistent_hash as H

    keys = [f"user-{i}" for i in range(20000)]
    ring = H.Ring([f"s{i}" for i in range(10)], vnodes=100)
    before = {k: ring.owner(k) for k in keys}
    load = Counter(before.values())
    assert (max(load.values()) / 2000, min(load.values()) / 2000) == (1.101, 0.8855)  # against a mean of 2000
    single = Counter(H.Ring([f"s{i}" for i in range(10)], vnodes=1).owner(k) for k in keys)
    assert max(single.values()) / 2000 == 2.5415  # one point per server: one server gets 2.5 times its share
    ring.add("s10")
    after = {k: ring.owner(k) for k in keys}
    moved = [k for k in keys if before[k] != after[k]]
    assert all(after[k] == "s10" for k in moved)  # keys move only to the new server
    assert len(moved) / len(keys) == 0.088  # against an ideal 1/11 = 0.091
    ring.remove("s3")
    gone = {k: ring.owner(k) for k in keys}
    assert all(gone[k] == after[k] for k in keys if after[k] != "s3")  # only s3's keys move
    assert all(gone[k] != "s3" for k in keys)
    by_mod = {k: f"s{H.h(k) % 10}" for k in keys}  # the mutant: hash mod the number of servers
    by_mod11 = {k: f"s{H.h(k) % 11}" for k in keys}
    assert sum(by_mod[k] != by_mod11[k] for k in keys) / len(keys) == 0.90675  # one more server moves 91 %


def t_count_min():
    import iv_count_min as CM

    r = np.random.default_rng(50)
    keys = (r.zipf(1.3, 200_000) % 50_000).tolist()  # a heavy-tailed stream of token ids
    true = Counter(keys)
    eps, delta = 0.001, 0.01
    w, d = math.ceil(math.e / eps), math.ceil(math.log(1 / delta))
    mut = patched("iv_count_min", "].min())", "].max())")  # the mutant: the largest row instead of the smallest
    sketches = {"rows": CM.CountMin(w, d, seed=1), "one row": CM.CountMin(w * d, 1, seed=1),
                "max": mut.CountMin(w, d, seed=1)}
    for k in keys:
        for sk in sketches.values():
            sk.add(k)
    err = {name: [sk.estimate(k) - true[k] for k in true] for name, sk in sketches.items()}
    assert (w, d, len(true)) == (2719, 5, 14731)
    assert min(min(e) for e in err.values()) >= 0  # never an undercount, whatever the rows
    assert np.mean([e > eps * len(keys) for e in err["rows"]]) <= delta  # the guarantee, met with room
    summary = {name: (round(float(np.mean(e)), 2), max(e)) for name, e in err.items()}
    assert summary["rows"] == (4.38, 30) and summary["one row"] == (13.18, 50725)  # same memory, one hash
    assert summary["max"][0] == 291.47  # the largest row: every collision of every row counts


def t_text_buffer():
    import iv_text_buffer as T

    r = rng(51)
    for _ in range(200):
        b, text, cur = T.Buffer(), "", 0
        for _ in range(60):
            op = r.randrange(3)
            if op == 0:
                s = "".join(r.choice("ab ") for _ in range(r.randrange(1, 4)))
                b.insert(s)
                text, cur = text[:cur] + s + text[cur:], cur + len(s)
            elif op == 1:
                k = r.randrange(0, 4)
                gone = b.delete(k)
                k = min(k, cur)
                text, cur = text[:cur - k] + text[cur:], cur - k
                assert gone == k
            else:
                k = r.randrange(-5, 6)
                b.move(k)
                cur = max(0, min(len(text), cur + k))
            assert b.text() == text and b.before_cursor(3) == text[max(0, cur - 3):cur]
    ops = [0]

    class StringBuffer:  # the mutant: one string, rebuilt on every keystroke
        def __init__(self):
            self.s, self.cur = "", 0

        def insert(self, text):
            ops[0] += len(self.s) + len(text)
            self.s = self.s[:self.cur] + text + self.s[self.cur:]
            self.cur += len(text)

    sb, tb = StringBuffer(), T.Buffer()
    for _ in range(2000):
        sb.insert("x")
        tb.insert("x")
    assert sb.s == tb.text() and ops[0] == sum(range(1, 2001))  # 2 million character copies for 2,000 keys


# ---------------------------------------------------------------- four stars
def t_aho_corasick():
    import iv_aho_corasick as A

    r = rng(52)
    for _ in range(300):
        words = list({"".join(r.choice("ab") for _ in range(r.randrange(1, 5))) for _ in range(r.randrange(1, 7))})
        text = "".join(r.choice("ab") for _ in range(r.randrange(0, 30)))
        brute = sorted((i, w) for w in words for i in range(len(text)) if text.startswith(w, i))
        assert A.find_all(text, words) == brute
    assert A.find_all("ushers", ["he", "she", "his", "hers"]) == [(1, "she"), (2, "he"), (2, "hers")]
    mut = patched("iv_aho_corasick", "            out[v] = out[v] + out[fail[v]]  # words that end as suffixes here\n", "")
    assert mut.find_all("ushers", ["he", "she", "his", "hers"]) == [(1, "she"), (2, "hers")]  # "he" inside "she" lost
    steps = [0]

    def naive(text, words):  # one scan per word, for the cost comparison
        out = []
        for w in words:
            for i in range(len(text)):
                steps[0] += 1
                if text.startswith(w, i):
                    out.append((i, w))
        return sorted(out)

    vocab = [f"tok{i}" for i in range(500)]
    text = " ".join(f"tok{(7 * i) % 500}" for i in range(400))
    assert naive(text, vocab) == A.find_all(text, vocab) and steps[0] == 500 * len(text)


def t_euler_rebuild():
    import iv_euler_rebuild as E

    r = rng(53)
    for _ in range(300):
        seq = [r.randrange(4) for _ in range(r.randrange(2, 12))]
        pairs = list(itertools.pairwise(seq))
        r.shuffle(pairs)
        got = E.rebuild(pairs)
        assert got is not None and Counter(itertools.pairwise(got)) == Counter(pairs)
    assert E.rebuild([(0, 1), (2, 3)]) is None  # two starts: the degree check
    cycles = [(0, 1), (1, 0), (2, 3), (3, 2)]  # every degree balances, but the walk from 0 covers two pairs
    assert E.rebuild(cycles) is None and E.rebuild([]) == []
    no_len = patched("iv_euler_rebuild", "    return path if len(path) == len(pairs) + 1 else None", "    return path")
    assert no_len.rebuild(cycles) == [0, 1, 0]  # the mutant without the length check
    assert E.rebuild([(0, 1), (0, 2)]) is None  # two starts
    assert E.rebuild([("the", "cat"), ("cat", "sat"), ("sat", "the"), ("the", "mat")]) == ["the", "cat", "sat", "the", "mat"]

    def walk(pairs):  # the mutant: follows unused pairs greedily, never backs up
        adj = {}
        for a, b in sorted(pairs, reverse=True):
            adj.setdefault(a, []).append(b)
        deg = Counter(a for a, _ in pairs)
        deg.subtract(Counter(b for _, b in pairs))
        u = next((v for v in deg if deg[v] == 1), min(adj))
        path = [u]
        while adj.get(u):
            u = adj[u].pop()
            path.append(u)
        return path

    stuck = [(0, 1), (0, 2), (2, 0)]  # 0 -> 1 first is a dead end that strands the loop through 2
    assert walk(stuck) == [0, 1] and E.rebuild(stuck) == [0, 2, 0, 1]


def t_offline_connect():
    import iv_offline_connect as O

    r = rng(54)
    for _ in range(200):
        n = r.randrange(1, 10)
        links = [(r.randrange(1, 20), a, b) for a in range(n) for b in range(a + 1, n) if r.random() < 0.3]
        queries = [(r.randrange(n), r.randrange(n), r.randrange(0, 22)) for _ in range(15)]
        got = O.within_latency(n, links, queries)
        for (a, b, lim), ans in zip(queries, got, strict=True):
            seen, todo = {a}, [a]
            while todo:
                u = todo.pop()
                for lat, x, y in links:
                    for p, q in ((x, y), (y, x)):
                        if p == u and lat <= lim and q not in seen:
                            seen.add(q)
                            todo.append(q)
            assert ans == (b in seen)
    mut = patched("iv_offline_connect", "for q in sorted(range(len(queries)), key=lambda q: queries[q][2]):",
                  "for q in range(len(queries)):")  # the mutant: queries in the order given
    links, queries = [(5, 0, 1), (1, 1, 2)], [(0, 2, 9), (0, 2, 2)]
    assert O.within_latency(3, links, queries) == [True, False] and mut.within_latency(3, links, queries) == [True, True]


def t_affine_align():
    import iv_affine_align as A

    def brute(a, b, ms=2, mm=-1, go=-3, ge=-1):  # every alignment, as a sequence of columns
        best = [float("-inf")]

        def go_(i, j, score, last):
            if i == len(a) and j == len(b):
                best[0] = max(best[0], score)
                return
            if i < len(a) and j < len(b):
                go_(i + 1, j + 1, score + (ms if a[i] == b[j] else mm), "M")
            if i < len(a):
                go_(i + 1, j, score + (ge if last == "X" else go), "X")
            if j < len(b):
                go_(i, j + 1, score + (ge if last == "Y" else go), "Y")
        go_(0, 0, 0, "M")
        return best[0]

    r = rng(55)
    for _ in range(200):
        a = "".join(r.choice("ACG") for _ in range(r.randrange(0, 6)))
        b = "".join(r.choice("ACG") for _ in range(r.randrange(0, 6)))
        assert A.align_score(a, b) == brute(a, b)
    one_gap = A.align_score("ACGTTTAC", "ACGAC")
    assert one_gap == 2 * 5 + (-3) + 2 * (-1)  # one gap of 3 costs -5, three gaps of 1 would cost -9
    mut = patched("iv_affine_align", "X[i - 1][j] + gap_extend)", "X[i - 1][j] + gap_open)")  # no cheaper extension
    assert mut.align_score("ACGTTTAC", "ACGAC") < one_gap


def t_assign_bitmask():
    import iv_assign_bitmask as B

    r = rng(56)
    for _ in range(200):
        n = r.randrange(1, 7)
        cost = [[r.randrange(1, 20) for _ in range(n)] for _ in range(n)]
        brute = min(sum(cost[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
        assert B.min_assignment(cost) == brute
    cost = [[1, 2, 100], [1, 100, 100], [100, 100, 1]]

    def greedy(cost):  # the mutant: each job takes its cheapest free machine, in order
        used, total = set(), 0
        for row in cost:
            j = min((j for j in range(len(row)) if j not in used), key=lambda j: row[j])
            used.add(j)
            total += row[j]
        return total

    assert greedy(cost) == 102 and B.min_assignment(cost) == 4
    assert math.factorial(12) // (2 ** 12 * 12) == 9745  # permutations against subset states for 12 jobs


def t_kth_pair_distance():
    import iv_kth_pair_distance as K

    r = rng(57)
    for _ in range(300):
        xs = [r.randrange(0, 50) for _ in range(r.randrange(2, 12))]
        d = sorted(abs(a - b) for a, b in itertools.combinations(xs, 2))
        for k in range(1, len(d) + 1):
            assert K.kth_pair_distance(xs, k) == d[k - 1]
    mut = patched("iv_kth_pair_distance", "if pairs_within(mid) >= k:", "if pairs_within(mid) > k:")
    assert K.kth_pair_distance([1, 3, 1], 1) == 0 and mut.kth_pair_distance([1, 3, 1], 1) == 2  # one past the answer


def t_lsm_merge():
    import iv_lsm_merge as L

    r = rng(58)
    T = L.TOMBSTONE
    for _ in range(300):
        runs = []
        for _ in range(r.randrange(1, 5)):
            keys = sorted(r.sample(range(20), r.randrange(0, 8)))
            runs.append([(k, T if r.random() < 0.2 else f"v{len(runs)}:{k}") for k in keys])
        want = {}
        for run in reversed(runs):  # oldest first: newer runs overwrite
            for k, v in run:
                want[k] = v
        assert list(L.merge_runs(runs)) == sorted((k, v) for k, v in want.items() if v is not T)
    newest, older = [("a", 2), ("b", T)], [("a", 1), ("b", 1), ("c", 1)]
    assert list(L.merge_runs([newest, older])) == [("a", 2), ("c", 1)]
    mut = patched("iv_lsm_merge", "        while heap and heap[0][0] == key:  # drop every older version of it\n",
                  "        for _ in range(1):  # the mutant: one version popped, older ones kept\n")
    MT = mut.TOMBSTONE
    assert list(mut.merge_runs([[("a", 2), ("b", MT)], [("a", 1), ("b", 1), ("c", 1)]])) == [
        ("a", 2), ("a", 1), ("b", 1), ("c", 1)]  # stale versions, and a deleted key back from the dead


def t_longest_repeat():
    import iv_longest_repeat as R

    r = rng(59)
    for _ in range(300):
        s = "".join(r.choice("ab") for _ in range(r.randrange(1, 25)))
        got = R.longest_repeat(s)
        best = max((len(s[i:j]) for i in range(len(s)) for j in range(i, len(s) + 1) if s.find(s[i:j], i + 1) != -1),
                   default=0)
        assert len(got) == best and (best == 0 or s.find(got) != s.rfind(got))
    assert R.longest_repeat("banana") == "ana" and R.longest_repeat("abcd") == ""
    mut = patched("iv_longest_repeat", "M, B = (1 << 61) - 1, 131", "M, B = 7, 131")  # a tiny modulus: many collisions
    trusting = patched("iv_longest_repeat", "M, B = (1 << 61) - 1, 131", "M, B = 7, 131",
                       more=[("if s[j:j + L] == s[i - L + 1:i + 1]:  # never trust a hash alone", "if True:")])
    letters = "abcdefghijklmnop"  # 14 windows of 3 in 7 hash values: a collision is certain
    assert R.repeated(letters, 3) is None and mut.repeated(letters, 3) is None
    assert trusting.repeated(letters, 3) is not None  # trusting the hash reports a repeat that is not there


# ---------------------------------------------------------------- one test per question, in the chapter's order
ORDER = [
    "dup_pairs", "pad_to_end", "rect_sum", "three_way", "best_checkpoint", "earliest_free", "lca_parents",
    "decode_ways", "rotated_search", "round_robin", "flatten", "sparse_dot", "longest_balanced", "circular_start",
    "pair_pack", "window_anagram", "next_perm", "expr_eval", "decode_nested", "cooldown", "no_adjacent",
    "serialize_tree", "tree_diameter", "critical_path", "bipartite", "kruskal", "lcs_diff", "min_pieces",
    "subset_split", "knapsack_evals", "throughput_search", "nearly_sorted", "weighted_median", "ttl_cache",
    "range_module", "shingles", "smallest_subseq", "smallest_range", "leaderboard", "scc", "zero_one_bfs", "k_hops",
    "matrix_chain", "viterbi", "distinct_subseq", "replicas_spread", "kth_sorted_matrix", "clock_cache",
    "autocomplete", "consistent_hash", "count_min", "text_buffer", "aho_corasick", "euler_rebuild",
    "offline_connect", "affine_align", "assign_bitmask", "kth_pair_distance", "lsm_merge", "longest_repeat",
]


def test_q1():
    globals()["t_dup_pairs"]()


def test_q2():
    globals()["t_pad_to_end"]()


def test_q3():
    globals()["t_rect_sum"]()


def test_q4():
    globals()["t_three_way"]()


def test_q5():
    globals()["t_best_checkpoint"]()


def test_q6():
    globals()["t_earliest_free"]()


def test_q7():
    globals()["t_lca_parents"]()


def test_q8():
    globals()["t_decode_ways"]()


def test_q9():
    globals()["t_rotated_search"]()


def test_q10():
    globals()["t_round_robin"]()


def test_q11():
    globals()["t_flatten"]()


def test_q12():
    globals()["t_sparse_dot"]()


def test_q13():
    globals()["t_longest_balanced"]()


def test_q14():
    globals()["t_circular_start"]()


def test_q15():
    globals()["t_pair_pack"]()


def test_q16():
    globals()["t_window_anagram"]()


def test_q17():
    globals()["t_next_perm"]()


def test_q18():
    globals()["t_expr_eval"]()


def test_q19():
    globals()["t_decode_nested"]()


def test_q20():
    globals()["t_cooldown"]()


def test_q21():
    globals()["t_no_adjacent"]()


def test_q22():
    globals()["t_serialize_tree"]()


def test_q23():
    globals()["t_tree_diameter"]()


def test_q24():
    globals()["t_critical_path"]()


def test_q25():
    globals()["t_bipartite"]()


def test_q26():
    globals()["t_kruskal"]()


def test_q27():
    globals()["t_lcs_diff"]()


def test_q28():
    globals()["t_min_pieces"]()


def test_q29():
    globals()["t_subset_split"]()


def test_q30():
    globals()["t_knapsack_evals"]()


def test_q31():
    globals()["t_throughput_search"]()


def test_q32():
    globals()["t_nearly_sorted"]()


def test_q33():
    globals()["t_weighted_median"]()


def test_q34():
    globals()["t_ttl_cache"]()


def test_q35():
    globals()["t_range_module"]()


def test_q36():
    globals()["t_shingles"]()


def test_q37():
    globals()["t_smallest_subseq"]()


def test_q38():
    globals()["t_smallest_range"]()


def test_q39():
    globals()["t_leaderboard"]()


def test_q40():
    globals()["t_scc"]()


def test_q41():
    globals()["t_zero_one_bfs"]()


def test_q42():
    globals()["t_k_hops"]()


def test_q43():
    globals()["t_matrix_chain"]()


def test_q44():
    globals()["t_viterbi"]()


def test_q45():
    globals()["t_distinct_subseq"]()


def test_q46():
    globals()["t_replicas_spread"]()


def test_q47():
    globals()["t_kth_sorted_matrix"]()


def test_q48():
    globals()["t_clock_cache"]()


def test_q49():
    globals()["t_autocomplete"]()


def test_q50():
    globals()["t_consistent_hash"]()


def test_q51():
    globals()["t_count_min"]()


def test_q52():
    globals()["t_text_buffer"]()


def test_q53():
    globals()["t_aho_corasick"]()


def test_q54():
    globals()["t_euler_rebuild"]()


def test_q55():
    globals()["t_offline_connect"]()


def test_q56():
    globals()["t_affine_align"]()


def test_q57():
    globals()["t_assign_bitmask"]()


def test_q58():
    globals()["t_kth_pair_distance"]()


def test_q59():
    globals()["t_lsm_merge"]()


def test_q60():
    globals()["t_longest_repeat"]()


def test_q_count():
    assert len(ORDER) == len(set(ORDER)) == 60
    assert {n[2:] for n in globals() if n.startswith("t_")} == set(ORDER)


def test_line_widths():
    for path in sorted((HERE.parent / "python").glob("*.py")):
        lines = path.read_text().splitlines()
        assert max(map(len, lines)) <= 88 and len(lines) <= 40, path.name
        assert path.read_text().isascii(), path.name
