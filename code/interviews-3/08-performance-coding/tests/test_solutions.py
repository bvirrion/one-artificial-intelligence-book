"""Book 22, chapter 8 (Performance Coding): every answer equal to the slow or reference version, and every stated cost
a count: bytes, operator calls, compiled graphs, autograd nodes, steps. No test reads a clock; timers are fakes.

Triton kernels run under TRITON_INTERPRET=1 on tiny shapes: behaviour and correctness, never speed. Each test also
runs a mutant, the classic wrong version written inline or patched in, which the same check must catch.
"""

import os

os.environ.setdefault("TRITON_INTERPRET", "1")  # before triton is imported anywhere

import itertools  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))

NONNUMERIC = {}
MUTANTS = Path(__import__("tempfile").mkdtemp(prefix="iv3_ch8_mutants_"))  # outside the repository


def patched(module, old, new, more=()):
    """A copy of python/<module>.py with texts replaced: the classic wrong version. Written to a file and imported,
    because Triton's jit reads a kernel's source from its file."""
    src = (HERE.parent / "python" / f"{module}.py").read_text()
    for o, n in [(old, new), *more]:
        assert src.count(o) == 1, o
        src = src.replace(o, n)
    MUTANTS.mkdir(parents=True, exist_ok=True)
    name = f"{module}_mutant_{abs(hash((old, new, tuple(more)))) % 10**8}"
    path = MUTANTS / f"{name}.py"
    path.write_text(src)
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rng(seed):
    return random.Random(seed)


class FakeClock:
    """A timer whose reading advances only when a fake workload says so."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- one star
def t_scatter_count():
    import iv_scatter_count as S

    r = np.random.default_rng(1)
    for _ in range(50):
        n, D, V = int(r.integers(0, 200)), int(r.integers(1, 5)), int(r.integers(1, 20))
        d, t = r.integers(0, D, n), r.integers(0, V, n)
        brute = np.zeros((D, V), dtype=np.int64)
        for a, b in zip(d, t, strict=True):
            brute[a, b] += 1
        assert np.array_equal(S.token_counts(d, t, D, V), brute)
        assert np.array_equal(S.token_counts_add_at(d, t, D, V), brute)
    d, t = np.array([0, 0, 0, 1]), np.array([7, 7, 7, 2])
    buffered = np.zeros((2, 10), dtype=np.int64)
    buffered[d, t] += 1  # the mutant: fancy-index +=, buffered, so a repeated pair counts once
    assert buffered[0, 7] == 1 and S.token_counts(d, t, 2, 10)[0, 7] == 3


def t_pairwise_dist():
    import iv_pairwise_dist as P

    r = np.random.default_rng(2)
    X, Y = r.normal(size=(30, 8)), r.normal(size=(20, 8))
    brute = np.array([[np.sum((x - y) ** 2) for y in Y] for x in X])
    assert np.allclose(P.sq_dists(X, Y), brute)
    E = (r.normal(size=(200, 64)) * 100 + 1000).astype(np.float32)  # large norms, float32, distance to itself
    raw = np.einsum("ij,ij->i", E, E)[:, None] + np.einsum("ij,ij->i", E, E)[None, :] - 2.0 * (E @ E.T)
    assert (np.diag(raw) < 0).sum() == 83 and np.isnan(np.sqrt(np.diag(raw))).sum() == 83
    assert not np.isnan(P.dists(E, E)).any() and (np.diag(P.sq_dists(E, E)) >= 0).all()


def t_gather_targets():
    import iv_gather_targets as G

    r = np.random.default_rng(3)
    logp = np.log(r.dirichlet(np.ones(50), size=64))
    t = r.integers(0, 50, 64)
    assert np.array_equal(G.target_logprobs(logp, t), np.array([logp[i, t[i]] for i in range(64)]))
    wrong = logp[:, t]  # the mutant: one index array, so every row is paired with every target
    assert wrong.shape == (64, 64) and np.array_equal(np.diag(wrong), G.target_logprobs(logp, t))
    assert wrong.nbytes == 64 * 64 * 8 and -wrong.mean() != G.nll(logp, t)


def t_median_timer():
    import iv_median_timer as M

    clock = FakeClock()
    costs = iter([0.50, 0.30, 0.20] + [0.010] * 9 + [0.400] + [0.010] * 10)  # first call, warm-up, one hiccup

    def work():
        clock.t += next(costs)

    out = M.time_it(work, repeat=20, warmup=3, timer=clock)
    assert out["first"] == 0.50 and out["median"] == pytest.approx(0.010)
    assert out["q90"] == pytest.approx(0.010) and out["q10"] == pytest.approx(0.010)
    timed = [0.010] * 9 + [0.400] + [0.010] * 10
    assert sum(timed) / 20 == pytest.approx(0.0295)  # the mean: three times the median, from one hiccup
    with_first = [0.50, 0.30, 0.20] + timed[:17]
    assert sum(with_first) / 20 == pytest.approx(0.078)  # no warm-up and a mean: about eight times too slow


def t_inplace_momentum():
    import iv_inplace_momentum as I

    torch.manual_seed(4)
    params = [torch.randn(5, 3), torch.randn(7)]
    bufs = [torch.zeros_like(p) for p in params]
    ref_p = [p.clone() for p in params]
    ref_b = [b.clone() for b in bufs]
    ptrs = [t.data_ptr() for t in params + bufs]
    for _ in range(3):
        grads = [torch.randn_like(p) for p in params]
        I.sgd_momentum_(params, grads, bufs, lr=0.1, mu=0.9, wd=0.01)
        for i in range(2):  # the out-of-place reference
            ref_b[i] = 0.9 * ref_b[i] + grads[i] + 0.01 * ref_p[i]
            ref_p[i] = ref_p[i] - 0.1 * ref_b[i]
    assert all(torch.allclose(a, b) for a, b in zip(params + bufs, ref_p + ref_b, strict=True))
    assert [t.data_ptr() for t in params + bufs] == ptrs  # same storage: the update is in place
    opt = torch.optim.SGD([torch.zeros(3, requires_grad=True)], lr=0.1, momentum=0.9, weight_decay=0.01)
    p = opt.param_groups[0]["params"][0]
    p2, b2 = [torch.zeros(3)], [torch.zeros(3)]
    for step in range(5):
        g = torch.full((3,), 1.0 + step)
        p.grad = g.clone()
        opt.step()
        I.sgd_momentum_(p2, [g], b2, lr=0.1, mu=0.9, wd=0.01)
        assert torch.allclose(p.detach(), p2[0])  # matches PyTorch's own SGD on every step

    def allocated(step):  # bytes the step allocates, read by the profiler
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            step()
        return sum(max(e.cpu_memory_usage, 0) for e in prof.key_averages())

    big = [torch.randn(500, 30)]
    gb, bb = [torch.randn(500, 30)], [torch.zeros(500, 30)]
    nbytes = big[0].numel() * 4
    assert allocated(lambda: I.sgd_momentum_(big, gb, bb, 0.1, 0.9, 0.01)) < 0.01 * nbytes
    # wrong: in place, but with temporaries; every data_ptr is unchanged, so only the allocation count sees it
    mut = patched("iv_inplace_momentum", "p.add_(b, alpha=-lr)", "p.sub_(lr * b)")
    ptr = big[0].data_ptr()
    assert allocated(lambda: mut.sgd_momentum_(big, gb, bb, 0.1, 0.9, 0.01)) >= nbytes
    assert big[0].data_ptr() == ptr


def t_masked_add():
    import iv_masked_add as A

    for n in (1, 63, 64, 65, 200):
        x, y = torch.randn(n), torch.randn(n)
        buf = torch.full((n + 64,), float("nan"))
        A.add(x, y, buf[:n])
        assert torch.equal(buf[:n], x + y) and buf[n:].isnan().all()
    mut = patched("iv_masked_add", "tl.store(out_ptr + offs, x + y, mask=mask)", "tl.store(out_ptr + offs, x + y)")
    x, y = torch.randn(65), torch.randn(65)
    buf = torch.full((65 + 64,), float("nan"))
    mut.add(x, y, buf[:65])
    assert torch.equal(buf[:65], x + y) and int((~buf[65:].isnan()).sum()) == 63  # 63 writes past the end


# ---------------------------------------------------------------- two stars
def t_segment_sum():
    import iv_segment_sum as S

    r = np.random.default_rng(10)
    for _ in range(200):
        lengths = r.integers(0, 4, int(r.integers(1, 8)))
        v = r.normal(size=int(lengths.sum()))
        ends = np.cumsum(lengths)
        brute = np.array([v[e - n:e].sum() for n, e in zip(lengths, ends, strict=True)])
        assert np.allclose(S.segment_sums(v, lengths), brute)
    v, lengths = np.array([1.0, 2.0, 3.0, 4.0]), np.array([2, 0, 2])
    starts = np.cumsum(lengths) - lengths
    assert np.add.reduceat(v, starts).tolist() == [3.0, 3.0, 7.0]  # the mutant: an empty segment gets v[start]
    assert S.segment_sums(v, lengths).tolist() == [3.0, 0.0, 7.0]
    with pytest.raises(IndexError):
        np.add.reduceat(v, np.array([0, 4]))  # and an empty last segment starts past the end
    assert np.isnan(S.segment_means(v, lengths)[1])


def t_packed_positions():
    import iv_packed_positions as P

    r = rng(11)
    for _ in range(200):
        lengths = [r.randrange(0, 6) for _ in range(r.randrange(1, 6))]
        want = [i for n in lengths for i in range(n)]
        assert P.packed_positions(lengths).tolist() == want
    assert P.packed_positions([3, 2, 4]).tolist() == [0, 1, 2, 0, 1, 0, 1, 2, 3]
    lengths = np.array([3, 2, 4])
    ends = np.cumsum(lengths)
    wrong = np.arange(9) - np.repeat(ends, lengths)  # the mutant: subtracts the ends, an inclusive prefix sum
    assert wrong.tolist() == [-3, -2, -1, -2, -1, -4, -3, -2, -1]


def t_doc_causal_mask():
    import iv_doc_causal_mask as D

    torch.manual_seed(12)
    lengths = [3, 1, 4]
    doc = torch.tensor([d for d, n in enumerate(lengths) for _ in range(n)])
    q, k, v = (torch.randn(8, 4) for _ in range(3))
    out = D.masked_attention(q, k, v, D.doc_causal_mask(doc))
    s = 0
    for n in lengths:  # each document alone, plain causal attention
        sl = slice(s, s + n)
        alone = torch.nn.functional.scaled_dot_product_attention(q[sl][None], k[sl][None], v[sl][None], is_causal=True)
        assert torch.allclose(out[sl], alone[0], atol=1e-6)
        s += n
    i = torch.arange(8)
    strict = (doc[:, None] == doc[None, :]) & (i[None, :] < i[:, None])  # the mutant: < instead of <=
    bad = D.masked_attention(q, k, v, strict)
    assert torch.isnan(bad).any(dim=1).tolist() == [True, False, False, True, True, False, False, False]
    assert D.doc_causal_mask(doc).sum().item() == 6 + 1 + 10  # T (T + 1) / 2 per document


def t_einsum_heads():
    import iv_einsum_heads as E

    torch.manual_seed(13)
    B, T, H, d = 2, 5, 3, 4
    q, k, v = (torch.randn(B, T, H, d) for _ in range(3))
    loops = torch.empty(B, H, T, T)
    for b, h, i, j in itertools.product(range(B), range(H), range(T), range(T)):
        loops[b, h, i, j] = q[b, i, h] @ k[b, j, h] / d**0.5
    assert torch.allclose(E.head_scores(q, k), loops, atol=1e-6)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2)
    assert torch.allclose(E.causal_attention(q, k, v), ref, atol=1e-6)
    mut = patched("iv_einsum_heads", '"bqhd,bkhd->bhqk"', '"bqhd,bkhd->bhkq"')  # the mutant: keys and queries swapped
    assert torch.allclose(mut.head_scores(q, k), loops.transpose(-1, -2))
    assert not torch.allclose(mut.causal_attention(q, k, v), ref, atol=1e-3)  # the mask now hides the past


def t_rolling_mean():
    import iv_rolling_mean as R

    r = np.random.default_rng(14)
    for _ in range(50):
        x = r.normal(size=int(r.integers(5, 60))).astype(np.float32)
        w = int(r.integers(1, len(x) + 1))
        brute = np.array([x[i:i + w].astype(np.float64).mean() for i in range(len(x) - w + 1)])
        assert np.allclose(R.rolling_mean(x, w), brute, atol=1e-6)
    x = (2.0 + 0.1 * np.random.default_rng(7).standard_normal(1_000_000)).astype(np.float32)
    ref = np.convolve(x.astype(np.float64), np.ones(100) / 100, mode="valid")
    c32 = np.concatenate([[0], np.cumsum(x)]).astype(np.float32)  # the mutant: a float32 running sum
    bad = (c32[100:] - c32[:-100]) / 100
    assert np.abs(R.rolling_mean(x, 100) - ref).max() < 2e-7
    assert round(float(np.abs(bad - ref).max()), 4) == 0.0157  # 0.8 % of a loss near 2, by the end


def t_hot_spot():
    import cProfile
    import pstats

    import iv_hot_spot as H
    import iv_hot_spot_slow as Slow

    r = rng(15)
    vocab = [f"w{i}" for i in range(2000)] + ["w5"]  # a duplicate: the first index wins in both
    texts = [[f"w{r.randrange(2500)}" for _ in range(50)] for _ in range(40)]
    assert H.encode(texts, vocab) == Slow.encode(texts, vocab)

    def calls(fn):
        prof = cProfile.Profile()
        prof.runcall(fn, texts, vocab)
        st = pstats.Stats(prof)
        return {k[2]: v[1] for k, v in st.stats.items()}  # function name -> number of calls

    slow, fast = calls(Slow.encode), calls(H.encode)
    known = sum(t in set(vocab) for toks in texts for t in toks)
    assert known == 1600
    assert slow["<method 'index' of 'list' objects>"] == known  # one O(V) scan per known token, plus `in`
    assert "<method 'index' of 'list' objects>" not in fast and fast["<method 'setdefault' of 'dict' objects>"] == 2001


def t_op_calls():
    import iv_op_calls as O
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(16)
    table = torch.randn(100, 8)
    lengths = [3, 0, 5, 1] * 16
    ids = torch.randint(0, 100, (sum(lengths),))
    offsets = torch.tensor([0, *itertools.accumulate(lengths)][:-1])
    assert torch.allclose(O.bag_means(table, ids, offsets), O.bag_means_loop(table, ids, offsets), atol=1e-6)
    ref = torch.nn.functional.embedding_bag(ids, table, offsets, mode="mean")
    assert torch.allclose(O.bag_means(table, ids, offsets), ref, atol=1e-6)

    def ops(fn):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            fn(table, ids, offsets)
        return sum(e.count for e in prof.key_averages())

    assert (ops(O.bag_means_loop), ops(O.bag_means)) == OP_COUNTS


OP_COUNTS = (730, 56)


def t_loss_graph_leak():
    import iv_loss_graph_leak as L

    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    batches = [(torch.randn(8, 4), torch.randn(8, 1)) for _ in range(20)]
    mean = L.train(model, opt, batches, torch.nn.functional.mse_loss)
    assert isinstance(mean, float)
    model2 = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.01)
    total, sizes = 0.0, []
    for x, y in batches:  # the mutant: the tensor itself is added to the total
        opt2.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model2(x), y)
        loss.backward()
        opt2.step()
        total = total + loss
        sizes.append(L.graph_nodes(total))
    assert sizes[:3] == GRAPH[0] and sizes[-1] == GRAPH[1]  # grows by a whole graph every step


GRAPH = ([11, 18, 25], 144)


def t_numpy_peak():
    import iv_numpy_peak as P

    s = np.random.default_rng(18).standard_normal((64, 512, 512)).astype(np.float32)

    def textbook(s):  # the mutant: exp of a temporary, then a division into a new array
        e = np.exp(s - s.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    assert np.allclose(textbook(s[:2]), P.softmax_rows(s[:2]))
    assert P.peak_bytes(textbook, s) / s.nbytes == pytest.approx(2.0, abs=0.01)
    assert P.peak_bytes(P.softmax_rows, s) / s.nbytes == pytest.approx(1.0, abs=0.01)
    x = np.ones(1_000_000)
    assert P.peak_bytes(lambda x: 2 * x + 1, x) / x.nbytes == pytest.approx(1.0, abs=0.01)  # temporary elided
    assert P.peak_bytes(lambda x: np.exp(2 * x), x) / x.nbytes == pytest.approx(2.0, abs=0.01)  # a call: not elided
    small = np.ones(1000)
    assert P.peak_bytes(lambda x: 2 * x + 1, small) / small.nbytes == pytest.approx(2.0, abs=0.1)  # below 256 KiB


def t_dtype_promotion():
    import iv_dtype_promotion as D
    import iv_numpy_peak as P

    s = np.ones((64, 512, 512), dtype=np.float32)
    assert (s / np.sqrt(64)).dtype == np.float64  # the mutant: a NumPy float64 scalar promotes the array
    assert D.scale_scores(s, 64).dtype == np.float32 and (s / 8.0).dtype == np.float32
    assert P.peak_bytes(lambda s: s / np.sqrt(64), s) / s.nbytes == pytest.approx(2.0, abs=0.01)
    assert P.peak_bytes(lambda s: D.scale_scores(s, 64), s) / s.nbytes == pytest.approx(1.0, abs=0.01)
    assert (s * np.float32(0.5)).dtype == np.float32 and (np.float32(1) * np.float64(1)).dtype == np.float64
    assert (torch.ones(2) / torch.tensor(8.0, dtype=torch.float64)).dtype == torch.float32  # PyTorch: no promotion
    assert D.softmax(s[:1], 64).dtype == np.float32 and np.allclose(D.softmax(s[:1], 64).sum(-1), 1.0)


def t_train_bytes():
    import iv_train_bytes as B

    torch.manual_seed(19)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 10))
    n = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters())
    model(torch.randn(4, 32)).sum().backward()
    before = B.training_bytes(model, opt)
    assert before == {"params": 4 * n, "grads": 4 * n, "optimiser": 0}  # the mutant: measured before a step
    opt.step()
    after = B.training_bytes(model, opt)
    assert after == {"params": 4 * n, "grads": 4 * n, "optimiser": 8 * n} and n == 2762
    assert sum(after.values()) == B.adam_bytes_per_param() * n == 16 * n
    assert B.adam_bytes_per_param(param=2, grad=2, master=4) == 16  # mixed precision saves nothing on states
    assert B.adam_bytes_per_param(param=2, grad=2, master=4) * 7_000_000_000 / 2**30 == pytest.approx(104.3, abs=0.1)


def t_kv_prealloc():
    import iv_kv_prealloc as K

    torch.manual_seed(20)
    L, B, H, d = 2, 3, 2, 4
    cache = K.KVCache(L, B, H, 16, d)
    ptr = cache.k.data_ptr()
    concat = [[None, None] for _ in range(L)]
    copied = [0, 0]  # elements written: by the cache, and by torch.cat
    for step in range(10):
        t = 5 if step == 0 else 1  # the prompt, then one token at a time
        for layer in range(L):
            k, v = torch.randn(B, H, t, d), torch.randn(B, H, t, d)
            ck, cv = cache.append(layer, k, v)
            ok, ov = concat[layer]
            concat[layer] = [k, v] if ok is None else [torch.cat([ok, k], 2), torch.cat([ov, v], 2)]
            copied[0] += k.numel()
            copied[1] += concat[layer][0].numel()  # the mutant: torch.cat copies the whole history each step
            assert torch.equal(ck, concat[layer][0]) and torch.equal(cv, concat[layer][1])
    assert cache.k.data_ptr() == ptr and cache.len == 14
    assert copied == [2 * 14 * B * H * d, 2 * (5 + sum(range(6, 15))) * B * H * d] == [672, 4560]
    with pytest.raises(ValueError):
        for layer in range(L):
            cache.append(layer, torch.randn(B, H, 3, d), torch.randn(B, H, 3, d))


# ---------------------------------------------------------------- three stars
def t_bucket_batches():
    import iv_bucket_batches as Bk

    def brute(lengths, B):  # every partition into ceil(n / B) groups of at most B
        best, m = None, -(-len(lengths) // B)

        def go(rest, cost, groups=0):
            nonlocal best
            if not rest:
                best = cost if groups == m and (best is None or cost < best) else best
                return
            first, others = rest[0], rest[1:]
            for k in range(min(B - 1, len(others)) + 1):
                for group in itertools.combinations(others, k):
                    g = (first, *group)
                    left = [x for x in others if x not in group]
                    go(left, cost + max(lengths[i] for i in g) * len(g) - sum(lengths[i] for i in g), groups + 1)
        go(list(range(len(lengths))), 0)
        return best

    r = rng(21)
    for _ in range(150):
        lengths = [r.randrange(1, 40) for _ in range(r.randrange(1, 8))]
        B = r.randrange(1, 5)
        pad, batches = Bk.min_padding(lengths, B)
        assert pad == brute(lengths, B) and sorted(i for b in batches for i in b) == list(range(len(lengths)))
        assert all(len(b) <= B for b in batches) and len(batches) == -(-len(lengths) // B) and pad == sum(
            max(lengths[i] for i in b) * len(b) - sum(lengths[i] for i in b) for b in batches)

    def waste(lengths, groups):
        return sum(max(lengths[i] for i in g) * len(g) - sum(lengths[i] for i in g) for g in groups)

    lengths = [1, 1, 1, 10, 10, 10, 10]
    order = sorted(range(7), key=lambda i: lengths[i])
    fixed = [order[k:k + 4] for k in range(0, 7, 4)]  # the mutant: sorted, then cut every B
    assert waste(lengths, fixed) == 27 and Bk.min_padding(lengths, 4)[0] == 0
    arrivals = [r.randrange(16, 2048) for _ in range(250)]  # prompt lengths in arrival order, 16 batches
    as_they_come = [list(range(k, min(k + 16, 250))) for k in range(0, 250, 16)]
    srt = sorted(range(250), key=lambda i: arrivals[i])
    sorted_cut = [srt[k:k + 16] for k in range(0, 250, 16)]
    assert (waste(arrivals, as_they_come), waste(arrivals, sorted_cut), Bk.min_padding(arrivals, 16)[0]) == BUCKET_WASTE


BUCKET_WASTE = (214847, 14079, 13905)


def t_interleave_drift():
    import iv_interleave_drift as I

    clock = FakeClock()
    calls = [0]

    def workload(base):
        def fn():
            calls[0] += 1
            clock.t += base * (1 + 0.01 * calls[0])  # the machine slows by 1 % per call: heat, other jobs
        return fn

    fa, fb = workload(1.0), workload(1.0)  # identical: the true ratio is 1
    ratio = I.compare(fa, fb, rounds=11, repeat=5, timer=clock)
    calls[0] = 0
    t0 = clock()
    for _ in range(55):
        fa()
    ta = clock() - t0
    t0 = clock()
    for _ in range(55):
        fb()
    tb = clock() - t0  # the mutant: all of a, then all of b
    assert round(ratio, 4) == RATIOS[0] and round(tb / ta, 4) == RATIOS[1]


RATIOS = (1.0, 1.4297)  # interleaved: exact; sequential: b looks 43 % slower


def t_chunked_ce():
    import iv_chunked_ce as C
    import iv_numpy_peak as P

    r = np.random.default_rng(22)
    N, d, V = 1000, 32, 4096
    h, W = r.normal(size=(N, d)).astype(np.float32), (0.1 * r.normal(size=(d, V))).astype(np.float32)
    t = r.integers(0, V, N)
    ht, Wt = torch.tensor(h, requires_grad=True), torch.tensor(W, requires_grad=True)
    loss = torch.nn.functional.cross_entropy(ht @ Wt, torch.tensor(t))
    loss.backward()
    got = C.chunked_ce(h, W, t, chunk=128)
    assert got[0] == pytest.approx(loss.item(), rel=1e-5)
    assert np.allclose(got[1], ht.grad.numpy(), atol=1e-6) and np.allclose(got[2], Wt.grad.numpy(), atol=1e-6)
    peaks = [P.peak_bytes(C.chunked_ce, h, W, t, c) / 1e6 for c in (128, N)]
    assert N * V * 4 == 16_384_000 and peaks == pytest.approx([4.85, 17.57], abs=0.1)  # MB; one chunk = no chunking
    mut = patched("iv_chunked_ce", "z /= N", "z /= len(z)")  # the mutant: each chunk's own mean
    bad = mut.chunked_ce(h, W, t, 128)
    assert bad[0] == pytest.approx(got[0])  # the loss is right, so a test of the loss alone passes
    assert np.allclose(bad[1][:128], got[1][:128] * N / 128, rtol=1e-4)  # gradients 7.8 times too large
    assert np.allclose(bad[1][-104:], got[1][-104:] * N / 104, rtol=1e-4)  # and the last, short chunk's 9.6 times
    # a confidently wrong token: logit 120 on class 0, target 1; the probability underflows float32
    zl = np.zeros((2, 8), np.float32)
    zl[0, 0] = 120.0
    eye = np.eye(8, dtype=np.float32)
    tt = np.array([1, 3])
    ref = torch.nn.functional.cross_entropy(torch.from_numpy(zl), torch.from_numpy(tt)).item()
    assert C.chunked_ce(zl, eye, tt, 1)[0] == pytest.approx(ref, rel=1e-6) and ref == pytest.approx(61.0397, abs=1e-3)
    old = patched("iv_chunked_ce", "loss += (np.log(total[:, 0]) - zt).sum()", "loss -= np.log(z[rows, t] / total[:, 0]).sum()")
    with np.errstate(divide="ignore"):
        assert old.chunked_ce(zl, eye, tt, 1)[0] == np.inf  # the log of a rounded probability


def t_checkpoint_saved():
    import iv_checkpoint_saved as C

    torch.manual_seed(23)
    blocks = [torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 64))
              for _ in range(4)]
    x = torch.randn(32, 64, requires_grad=True)
    grads = []
    sizes = []
    for recompute in (False, True):
        out, nbytes = C.saved_bytes(C.run_blocks, blocks, x, recompute)
        out.sum().backward()
        grads.append([x.grad.clone()] + [p.grad.clone() for b in blocks for p in b.parameters()])
        x.grad = None
        for b in blocks:
            b.zero_grad(set_to_none=True)
        sizes.append(nbytes)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*grads, strict=True))
    assert sizes == SAVED


SAVED = [294912, 32768]  # 4 x (8,192 + 32,768 + 32,768), and 4 x 8,192: each block's input


def t_row_softmax():
    import iv_row_softmax as S

    torch.manual_seed(24)
    for rows, cols in ((1, 1), (3, 37), (5, 64), (2, 100)):
        x = torch.randn(rows, cols) * 4
        assert torch.allclose(S.softmax(x), torch.softmax(x, 1), atol=1e-6)
    x = torch.randn(4, 37) * 3 - 20  # all negative: padding read as 0 would win the max
    mut = patched("iv_row_softmax", 'other=-float("inf")', "other=0.0")
    assert torch.allclose(S.softmax(x), torch.softmax(x, 1), atol=1e-6)
    bad = mut.softmax(x)
    assert bad.sum(1).max() < 1e-6  # the 27 padded zeros dominate: every real probability rounds to almost 0


def t_tiled_matmul():
    import iv_tiled_matmul as M

    torch.manual_seed(25)
    for m, k, n in ((1, 1, 1), (16, 16, 16), (20, 37, 23), (33, 5, 17)):
        a, b = torch.randn(m, k), torch.randn(k, n)
        assert torch.allclose(M.matmul(a, b), a @ b, atol=1e-4)
    a, b = torch.randn(20, 37), torch.randn(37, 23)
    assert torch.allclose(M.matmul(a.t().contiguous().t(), b), a @ b, atol=1e-4)  # strides, not shapes
    mut = patched("iv_tiled_matmul", "range(0, K, BK)", "range(0, K - BK + 1, BK)")  # the mutant: K rounded down
    assert torch.allclose(mut.matmul(a[:, :32], b[:32]), a[:, :32] @ b[:32], atol=1e-4)  # 32 = 2 BK: fine
    assert torch.allclose(mut.matmul(a, b), a[:, :32] @ b[:32], atol=1e-4)  # 37: the last 5 terms dropped


def t_rmsnorm_fused():
    import iv_rmsnorm_fused as R

    torch.manual_seed(26)

    def ref(x, r, w):
        s = x + r
        return s * torch.rsqrt(s.pow(2).mean(1, keepdim=True) + 1e-6) * w, s

    for n in (1, 37, 64, 100):
        x, r, w = torch.randn(3, n), torch.randn(3, n), torch.randn(n)
        out, res = R.add_rmsnorm(x, r, w)
        want = ref(x, r, w)
        assert torch.allclose(out, want[0], atol=1e-5) and torch.equal(res, want[1])
    mut = patched("iv_rmsnorm_fused", "/ n + eps", "/ BLOCK + eps")  # the mutant: mean over the padded block
    x, r, w = torch.randn(3, 64), torch.randn(3, 64), torch.randn(64)
    assert torch.allclose(mut.add_rmsnorm(x, r, w)[0], ref(x, r, w)[0], atol=1e-5)  # a power of two hides it
    x, r, w = torch.randn(3, 37), torch.randn(3, 37), torch.randn(37)
    ratio = (mut.add_rmsnorm(x, r, w)[0] / ref(x, r, w)[0]).mean().item()
    assert ratio == pytest.approx((64 / 37) ** 0.5, rel=1e-4)  # every output too large by sqrt(64/37)


def t_recompiles():
    import logging

    import iv_recompiles as R
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters

    logging.getLogger("torch._dynamo").setLevel(logging.ERROR)
    assert dynamo.config.recompile_limit == 8

    def run(dynamic, bucketed):
        dynamo.reset()
        counters.clear()
        g = torch.compile(R.masked_mean, backend="eager", dynamic=dynamic)
        for L in range(1, 41):
            x, m = torch.randn(2, L, 8), torch.rand(2, L) < 0.8
            m[:, 0] = True
            got = R.padded(g, x, m) if bucketed else g(x, m)
            assert torch.allclose(got, R.masked_mean(x, m), atol=1e-6)
        return counters["stats"]["unique_graphs"], counters["frames"]["total"]

    assert run(False, False) == (8, 9)  # the mutant: one graph per length, then the limit; lengths 9 to 40 run eagerly
    assert run(False, True) == (3, 3)  # buckets 16, 32, 48
    assert run(None, False) == (2, 2)  # the default: a second length makes the sequence dimension dynamic
    assert R.bucket(1) == 16 and R.bucket(16) == 16 and R.bucket(17) == 32


# ---------------------------------------------------------------- four stars
def t_flash_attention():
    import iv_flash_attention as F

    torch.manual_seed(27)
    for B, H, T, D in ((1, 1, 1, 16), (2, 2, 16, 16), (1, 3, 37, 16), (2, 1, 50, 32)):
        q, k, v = (torch.randn(B, H, T, D) for _ in range(3))
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert torch.allclose(F.attention(q, k, v), ref, atol=1e-5)
    mut = patched("iv_flash_attention", "acc = acc * alpha[:, None] + tl.dot(p, v)", "acc = acc + tl.dot(p, v)")
    q, k, v = (torch.randn(1, 1, 16, 16) for _ in range(3))  # one key block: nothing to rescale
    assert torch.allclose(mut.attention(q, k, v), F.attention(q, k, v), atol=1e-5)
    q, k, v = (torch.randn(1, 1, 37, 16) for _ in range(3))
    err = (mut.attention(q, k, v) - F.attention(q, k, v)).abs().amax(-1)[0, 0]
    assert err[:16].max() < 1e-5 and (err[16:] > 1e-3).sum() == WRONG_ROWS  # rows whose max grows in a later block
    big = torch.randn(1, 1, 37, 16) * 30  # large scores: without the running max, exp overflows
    naive = torch.exp(big @ big.transpose(-1, -2) / 4)
    assert torch.isinf(naive).any() and torch.isfinite(F.attention(big, big, big)).all()


def t_triton_ce():
    import iv_triton_ce as C

    torch.manual_seed(28)
    for N, V in ((1, 1), (3, 64), (4, 65), (5, 1000)):
        z, t = torch.randn(N, V) * 5, torch.randint(0, V, (N,))
        want = torch.nn.functional.cross_entropy(z, t, reduction="none")
        assert torch.allclose(C.cross_entropy(z, t), want, atol=1e-4)
    z = torch.randn(4, 1000) * 5
    z[:, 900] = 100.0  # the largest logit comes in a late chunk, and exp(100) overflows float32
    t = torch.tensor([900, 3, 500, 999])
    want = torch.nn.functional.cross_entropy(z, t, reduction="none")
    assert torch.allclose(C.cross_entropy(z, t), want, atol=1e-4)
    mut = patched("iv_triton_ce", "s = s * tl.exp(m - m_new) + tl.sum", "s = s + tl.sum")  # no rescaling
    assert not torch.allclose(mut.cross_entropy(z, t), want, atol=1e-2)
    assert torch.isinf(torch.exp(z).sum(1)).all()  # the textbook formula, unshifted


def t_continuous_batching():
    import iv_continuous_batching as CB

    def static(requests, max_batch):  # the mutant: a batch runs until its longest request is done
        finish, step, i = [None] * len(requests), 0, 0
        while i < len(requests):
            step = max(step, requests[i][0])
            batch = [j for j in range(i, min(i + max_batch, len(requests))) if requests[j][0] <= step]
            longest = max(requests[j][2] for j in batch)
            for j in batch:
                finish[j] = step + longest  # results are returned together
            step += longest
            i += len(batch)
        return finish

    def reference(requests, max_batch, cap):  # the rules, one token at a time, as plainly as possible
        left, done, run, t = {}, {}, [], 0
        queue = list(range(len(requests)))
        while len(done) < len(requests):
            while queue and requests[queue[0]][0] <= t and len(run) < max_batch and sum(
                    requests[j][1] + requests[j][2] for j in run) + requests[queue[0]][1] + requests[queue[0]][2] <= cap:
                j = queue.pop(0)
                run.append(j)
                left[j] = requests[j][2]
            for j in list(run):
                left[j] -= 1
                if left[j] == 0:
                    run.remove(j)
                    done[j] = t + 1
            t += 1
        return [done[j] for j in range(len(requests))]

    r = rng(29)
    for _ in range(200):
        reqs, t = [], 0
        for _ in range(r.randrange(1, 15)):
            t += r.randrange(0, 4)
            reqs.append((t, r.randrange(1, 20), r.randrange(1, 30)))
        cap, mb = r.randrange(50, 120), r.randrange(1, 6)
        assert CB.continuous(reqs, mb, cap) == reference(reqs, mb, cap)
    r = rng(30)
    reqs = [(0, 10, 2 if i % 4 else 60) for i in range(16)]  # one long answer in every four
    cont, stat = CB.continuous(reqs, 4, 10_000), static(reqs, 4)
    lat = [sum(f - a for f, (a, _, _) in zip(x, reqs, strict=True)) / len(reqs) for x in (cont, stat)]
    assert (max(cont), max(stat)) == MAKESPAN and [round(v, 2) for v in lat] == LATENCY
    with pytest.raises(ValueError):
        CB.continuous([(0, 50, 60)], 4, 100)


WRONG_ROWS = 12
MAKESPAN = (72, 240)
LATENCY = [31.12, 150.0]


def t_prefix_cache():
    import iv_prefix_cache as Pc

    r = rng(32)
    system = [r.randrange(1000) for _ in range(64)]  # a shared system prompt: 4 blocks of 16
    templates = [system + [r.randrange(1000) for _ in range(32)] for _ in range(3)]  # three few-shot variants
    requests = []
    for _ in range(100):
        t = r.choice(templates) if r.random() < 0.8 else [r.randrange(1000) for _ in range(96)]
        requests.append(t + [r.randrange(1000) for _ in range(r.randrange(5, 60))])
    cache, seen, computed, plain = Pc.PrefixCache(num_blocks=4096, block_size=16), set(), 0, 0
    for toks in requests:
        want = len(toks)  # the reference: a full block is free if this exact prefix was ever cached
        for i in range(len(toks) // 16):
            prefix = tuple(toks[:(i + 1) * 16])
            if prefix in seen:
                want -= 16
            seen.add(prefix)
        got, blocks = cache.acquire(toks)
        assert got == want
        cache.release(blocks)
        computed, plain = computed + got, plain + len(toks)
    assert (computed, plain) == PREFILL
    small = Pc.PrefixCache(num_blocks=3, block_size=2)
    c1, b1 = small.acquire([1, 2, 3, 4])
    c2, b2 = small.acquire([1, 2, 5, 6])  # shares the first block
    assert (c1, c2) == (4, 2) and b1[0] == b2[0] and len(small.free) == 0
    with pytest.raises(MemoryError):
        small.acquire([7, 8])  # every block is in use: nothing may be evicted
    small.release(b1)
    assert small.acquire([7, 8]) == (2, [b1[1]])  # the idle block [3, 4] goes; [1, 2] is still in use
    cache = Pc.PrefixCache(3, 2)
    _, x = cache.acquire([1, 2, 3, 4])
    _, z = cache.acquire([1, 2, 5, 6])
    with pytest.raises(MemoryError):  # shares its first block, then fails on the second
        cache.acquire([1, 2, 7, 8])
    assert cache.refs[x[0]] == 2  # nothing was taken: the shared block's count is unchanged
    cache.release(x)
    cache.release(z)
    assert all(v == 0 for v in cache.refs.values()) and len(cache.idle) == 3  # every block evictable again
    mut = patched("iv_prefix_cache", "parent := (parent, tuple(", "parent := (None, tuple(")  # no parent
    m = mut.PrefixCache(8, 2)
    m.acquire([1, 2, 9, 9])
    assert m.acquire([3, 4, 9, 9])[0] == 2  # reuses [9, 9] computed after a different first block: wrong KV
    good = Pc.PrefixCache(8, 2)
    good.acquire([1, 2, 9, 9])
    assert good.acquire([3, 4, 9, 9])[0] == 4


PREFILL = (5126, 12934)


# ---------------------------------------------------------------- one test per question, in the chapter's order
ORDER = [
    "scatter_count", "pairwise_dist", "gather_targets", "median_timer", "inplace_momentum", "masked_add",
    "segment_sum", "packed_positions", "doc_causal_mask", "einsum_heads", "rolling_mean", "hot_spot", "op_calls",
    "loss_graph_leak", "numpy_peak", "dtype_promotion", "train_bytes", "kv_prealloc", "bucket_batches",
    "interleave_drift", "chunked_ce", "checkpoint_saved", "row_softmax", "tiled_matmul", "rmsnorm_fused",
    "recompiles", "flash_attention", "triton_ce", "continuous_batching", "prefix_cache",
]


def test_q1():
    globals()["t_scatter_count"]()


def test_q2():
    globals()["t_pairwise_dist"]()


def test_q3():
    globals()["t_gather_targets"]()


def test_q4():
    globals()["t_median_timer"]()


def test_q5():
    globals()["t_inplace_momentum"]()


def test_q6():
    globals()["t_masked_add"]()


def test_q7():
    globals()["t_segment_sum"]()


def test_q8():
    globals()["t_packed_positions"]()


def test_q9():
    globals()["t_doc_causal_mask"]()


def test_q10():
    globals()["t_einsum_heads"]()


def test_q11():
    globals()["t_rolling_mean"]()


def test_q12():
    globals()["t_hot_spot"]()


def test_q13():
    globals()["t_op_calls"]()


def test_q14():
    globals()["t_loss_graph_leak"]()


def test_q15():
    globals()["t_numpy_peak"]()


def test_q16():
    globals()["t_dtype_promotion"]()


def test_q17():
    globals()["t_train_bytes"]()


def test_q18():
    globals()["t_kv_prealloc"]()


def test_q19():
    globals()["t_bucket_batches"]()


def test_q20():
    globals()["t_interleave_drift"]()


def test_q21():
    globals()["t_chunked_ce"]()


def test_q22():
    globals()["t_checkpoint_saved"]()


def test_q23():
    globals()["t_row_softmax"]()


def test_q24():
    globals()["t_tiled_matmul"]()


def test_q25():
    globals()["t_rmsnorm_fused"]()


def test_q26():
    globals()["t_recompiles"]()


def test_q27():
    globals()["t_flash_attention"]()


def test_q28():
    globals()["t_triton_ce"]()


def test_q29():
    globals()["t_continuous_batching"]()


def test_q30():
    globals()["t_prefix_cache"]()


def test_q_count():
    assert len(ORDER) == len(set(ORDER)) == 30
    assert {n[2:] for n in globals() if n.startswith("t_")} == set(ORDER)


def test_line_widths():
    for path in sorted((HERE.parent / "python").glob("*.py")):
        lines = path.read_text().splitlines()
        assert max(map(len, lines)) <= 88 and len(lines) <= 40, path.name
        assert path.read_text().isascii(), path.name
