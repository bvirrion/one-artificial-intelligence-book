"""Book 22, chapter 4 (Implement the Parts of a Language Model): every part against the lab, PyTorch or a brute force.

Oracles: lab.tokenizer, lab.gpt, lab.kv, lab.sampling and lab.accounting (the series' frozen reference code), PyTorch
autograd, torch.utils.flop_counter, and exhaustive search on tiny cases. The classic wrong version is written inline
and must fail the same check. Question numbers appear here only as test_q<N>. No test asserts a timing.
"""

import copy
import math
import sys
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import iv_beam  # noqa: E402
import iv_beam_cache  # noqa: E402
import iv_block_np  # noqa: E402
import iv_bpe_encode  # noqa: E402
import iv_bpe_fast  # noqa: E402
import iv_bpe_train  # noqa: E402
import iv_bt_loss  # noqa: E402
import iv_causal_offset  # noqa: E402
import iv_chat_collate  # noqa: E402
import iv_count_params  # noqa: E402
import iv_decay_groups  # noqa: E402
import iv_doc_mask  # noqa: E402
import iv_dpo  # noqa: E402
import iv_dpo_train  # noqa: E402
import iv_flops  # noqa: E402
import iv_gpt_np  # noqa: E402
import iv_gqa  # noqa: E402
import iv_greedy_batch  # noqa: E402
import iv_grpo_adv  # noqa: E402
import iv_grpo_loss  # noqa: E402
import iv_kl_estimators  # noqa: E402
import iv_kl_reward  # noqa: E402
import iv_kv_attention  # noqa: E402
import iv_kv_bytes  # noqa: E402
import iv_lm_windows  # noqa: E402
import iv_merge_vec  # noqa: E402
import iv_overfit_gpt  # noqa: E402
import iv_packing  # noqa: E402
import iv_padded_gen  # noqa: E402
import iv_padded_step  # noqa: E402
import iv_paged  # noqa: E402
import iv_paged_attn  # noqa: E402
import iv_perplexity  # noqa: E402
import iv_rep_penalty  # noqa: E402
import iv_resume  # noqa: E402
import iv_rm_last  # noqa: E402
import iv_rope  # noqa: E402
import iv_rope_cache  # noqa: E402
import iv_roundtrip  # noqa: E402
import iv_row_seeds  # noqa: E402
import iv_seq_logprob  # noqa: E402
import iv_sft_labels  # noqa: E402
import iv_specials  # noqa: E402
import iv_stop_strings  # noqa: E402
import iv_strided_ppl  # noqa: E402
import iv_temperature  # noqa: E402
import iv_tie  # noqa: E402
import iv_top_k  # noqa: E402
import iv_top_p  # noqa: E402
import iv_utf8_stream  # noqa: E402
import iv_window_cache  # noqa: E402
from lab import accounting, sampling  # noqa: E402
from lab import tokenizer as labtok  # noqa: E402
from lab.corpus import load_text  # noqa: E402
from lab.gpt import GPT, GPTConfig, init_weights  # noqa: E402
from lab.kv import KVCache  # noqa: E402

NONNUMERIC = {}
EXTRA = " Café naïve 中文 \U0001f600 \U0001f469‍\U0001f4bb क्ष résumé\r\n\t end."


def rng(seed=0):
    return np.random.default_rng(seed)


@lru_cache(maxsize=1)
def text():
    return load_text("base")[:20000] + EXTRA * 20


@lru_cache(maxsize=1)
def merges():
    return labtok.train(text(), 300)


def tok():
    return labtok.Tokenizer(merges())


def tiny(seed=0, V=40, d=32, heads=4, layers=2, block=32, std=0.3, double=True):
    torch.manual_seed(seed)
    m = GPT(GPTConfig(V, d, heads, layers, block))
    m.apply(lambda mod: init_weights(mod, std))  # sharper than 0.02: argmax ties become impossible
    return (m.double() if double else m).eval()


# ------------------------------------------------------------------------------------------- one star
def test_q1():
    t = tok()
    assert iv_roundtrip.roundtrip_failures(t, rng(1)) == []

    # wrong: decoding token by token splits multi-byte characters
    class PerToken:
        vocab_size = t.vocab_size
        encode = staticmethod(t.encode)

        @staticmethod
        def decode(ids):
            return "".join(t.token_text(i) for i in ids)

    assert len(iv_roundtrip.roundtrip_failures(PerToken, rng(1))) == 186


def test_q2():
    future = torch.triu(torch.ones(32, 32, dtype=torch.bool), diagonal=1)
    for start, end in ((0, 7), (5, 6), (10, 14), (0, 1)):
        got = iv_causal_offset.causal_mask(end - start, end)
        assert np.array_equal(got, ~future[start:end, :end].numpy())
    assert np.array_equal(iv_causal_offset.causal_mask(4, 4), np.tril(np.ones((4, 4), dtype=bool)))
    with pytest.raises(ValueError):
        iv_causal_offset.causal_mask(5, 3)
    # wrong: the square causal mask's lower triangle, without the offset: the new query sees one key
    assert np.tril(np.ones((1, 6), dtype=bool)).sum() == 1
    assert iv_causal_offset.causal_mask(1, 6).sum() == 6


def test_q3():
    m = tiny(double=False)
    counts, total = iv_count_params.count_by_component(m)
    assert total == sum(p.numel() for p in m.parameters()) == accounting.parameters(m.cfg)["total"]
    assert counts["token"] == 40 * 32 and counts["head"] == 40 * 32
    iv_tie.tie_embeddings(m)
    counts2, total2 = iv_count_params.count_by_component(m)
    assert total2 == total - 40 * 32 and "head" not in counts2
    # wrong: summing the state_dict counts the shared matrix twice
    assert sum(v.numel() for v in m.state_dict().values()) == total2 + 40 * 32
    # the stem asks for trainable values: a frozen tensor is left out
    m.norm.weight.requires_grad_(False)
    assert iv_count_params.count_by_component(m)[1] == total2 - m.norm.weight.numel()


def test_q4():
    tokens = np.arange(50)
    g = rng(4)
    x, y = iv_lm_windows.lm_windows(tokens, 10, 2000, g)
    assert x.shape == y.shape == (2000, 10) and (y == x + 1).all()
    assert x[:, 0].max() == 39 and x[:, 0].min() == 0  # every start from 0 to len - T - 1 occurs
    x, y = iv_lm_windows.lm_windows(tokens, 49, 3, g)
    assert (x[:, 0] == 0).all() and y[0, -1] == 49
    with pytest.raises(ValueError):
        iv_lm_windows.lm_windows(tokens, 50, 1, g)
    # wrong: an inclusive high runs one past the end for the window that starts last
    starts = rng(5).integers(0, len(tokens) - 10 + 1, size=2000)
    with pytest.raises(IndexError):
        tokens[starts[:, None] + np.arange(11)]


def test_q5():
    V = 50
    nll = np.full((2, 4), math.log(V))
    assert iv_perplexity.perplexity(nll, np.ones((2, 4))) == pytest.approx(V)
    nll = np.array([[1.0, 2.0, 99.0, 99.0], [3.0, 1.0, 1.0, 1.0]])
    mask = np.array([[1, 1, 0, 0], [1, 1, 1, 1]])
    assert iv_perplexity.perplexity(nll, mask) == pytest.approx(math.exp(9 / 6))
    # wrong: the mean of the per-sequence perplexities weighs a short sequence like a long one
    per_seq = np.exp((nll * mask).sum(1) / mask.sum(1)).mean()
    assert per_seq == pytest.approx((math.exp(1.5) + math.exp(1.5)) / 2)
    nll2 = np.array([[4.0, 4.0, 0, 0], [1.0, 1.0, 1.0, 1.0]])
    wrong = np.exp((nll2 * mask).sum(1) / mask.sum(1)).mean()
    assert wrong == pytest.approx((math.exp(4) + math.e) / 2) and wrong > iv_perplexity.perplexity(nll2, mask) * 2


def test_q6():
    logits = np.tile([2.0, 1.0, 0.0, -1.0], (40000, 1))
    for temp in (0.5, 1.0, 2.0):
        draws = iv_temperature.sample(logits, temp, rng(6))
        freq = np.bincount(draws, minlength=4) / len(draws)
        z = logits[0] / temp
        p = np.exp(z - z.max())
        p /= p.sum()
        assert np.abs(freq - p).max() < 0.01
    assert (iv_temperature.sample(logits[:5], 0, rng(7)) == 0).all()
    with np.errstate(over="raise", invalid="raise"):
        big = iv_temperature.sample(np.array([[1000.0, 999.0, -1000.0]] * 2000), 1.0, rng(8))
    assert np.bincount(big, minlength=3)[2] == 0 and abs((big == 0).mean() - 1 / (1 + math.exp(-1))) < 0.03
    # wrong: dividing by the temperature after the softmax changes nothing once normalised
    p = np.exp(logits[0] - logits[0].max())
    assert np.allclose((p / 0.5) / (p / 0.5).sum(), p / p.sum())


def test_q7():
    g = rng(7)
    z = g.normal(size=(6, 30))
    for k in (1, 3, 10, 30, 50):
        got = iv_top_k.top_k_filter(z, k)
        ref = sampling.filter_logits(torch.tensor(z), top_k=k).numpy()
        assert np.array_equal(got, ref)
    tie = np.array([[3.0, 3.0, 3.0, 1.0]])
    assert np.isfinite(iv_top_k.top_k_filter(tie, 2)).sum() == 3  # all three tied tokens survive
    # wrong: argsort()[:k] on the logits keeps the k SMALLEST
    small = np.argsort(z[0])[:3]
    assert set(small) != set(np.flatnonzero(np.isfinite(iv_top_k.top_k_filter(z[:1], 3)[0])))


def test_q8():
    cfg = GPTConfig(64, 48, 6, 3, 40)
    assert iv_kv_bytes.kv_cache_bytes(3, 6, 8, 40, B=5, dtype_bytes=4) == KVCache(cfg, batch_size=5).bytes()
    mha = iv_kv_bytes.kv_cache_bytes(32, 32, 128, 4096)
    gqa = iv_kv_bytes.kv_cache_bytes(32, 8, 128, 4096)
    assert mha == 2**31 and gqa == 2**29
    assert iv_kv_bytes.kv_cache_bytes(32, 8, 128, 4096, B=16) == 8 * 2**30
    # wrong: forgetting the factor 2 for values gives half
    assert 32 * 32 * 4096 * 128 * 2 == mha // 2


def test_q9():
    ids = np.arange(10, 20)
    role = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1], dtype=bool)  # user, assistant, user, assistant
    x, y = iv_sft_labels.sft_pairs(ids, role)
    assert x.tolist() == list(range(10, 19))
    assert y.tolist() == [-100, -100, 13, 14, 15, -100, -100, 18, 19]
    # wrong: the role of the INPUT token decides; the first answer token goes untrained, a user token is trained
    w = ids[1:].copy()
    w[~role[:-1]] = -100
    assert w.tolist() == [-100, -100, -100, 14, 15, 16, -100, -100, 19]


def test_q10():
    torch.manual_seed(10)
    logits = torch.randn(3, 7, 11, dtype=torch.float64)
    ids = torch.randint(0, 11, (3, 7))
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 1, 1]])
    got = iv_seq_logprob.sequence_logprob(logits, ids, mask)
    ref = torch.zeros(3, dtype=torch.float64)
    for b in range(3):
        for t in range(1, 7):
            if mask[b, t]:
                ref[b] += logits[b, t - 1].log_softmax(-1)[ids[b, t]]
    assert torch.allclose(got, ref)
    # wrong: no shift scores each token with the logits computed at its own position
    wrong = (logits.log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1) * mask).sum(-1)
    assert not torch.allclose(wrong, ref)


def test_q11():
    g = rng(11)
    c, r = g.normal(size=8) * 3, g.normal(size=8) * 3
    loss, gc, gr = iv_bt_loss.bradley_terry(c, r)
    tc, tr = torch.tensor(c, requires_grad=True), torch.tensor(r, requires_grad=True)
    ref = -F.logsigmoid(tc - tr).mean()
    ref.backward()
    assert loss == pytest.approx(ref.item()) and np.allclose(gc, tc.grad) and np.allclose(gr, tr.grad)
    with np.errstate(over="raise", invalid="raise"):
        big, g1, _ = iv_bt_loss.bradley_terry(np.array([-400.0]), np.array([400.0]))
    assert big == pytest.approx(800.0) and g1[0] == pytest.approx(-1.0)
    # wrong: log(sigmoid(m)) computed naively is -inf at m = -800
    with np.errstate(divide="ignore", over="ignore"):
        assert np.isinf(-np.log(1 / (1 + np.exp(800.0))))


def test_q12():
    m = tiny(12)
    torch.manual_seed(12)
    ids = torch.randint(0, 40, (3, 4))
    free = sampling.generate(m, ids, 8, temperature=0)
    stop = int(free[0, 6])  # a token row 0 writes at its third step
    got = iv_greedy_batch.greedy(m, ids, 8, stop=stop, pad=0)
    for b in range(3):
        row, ref = got[b].tolist(), free[b].tolist()
        gen = ref[4:]
        cut = gen.index(stop) + 1 if stop in gen else len(gen)
        assert row[: 4 + cut] == ref[: 4 + cut]  # identical up to and including the stop token
        assert all(t == 0 for t in row[4 + cut :])  # then padding
    assert got.shape[1] <= 12


# ------------------------------------------------------------------------------------------- two stars
def test_q13():
    g = rng(13)
    for _ in range(300):
        ids = g.integers(0, 3, size=int(g.integers(0, 20))).tolist()
        pair = tuple(g.integers(0, 3, size=2).tolist())
        assert iv_merge_vec.merge_pair(ids, pair, 9).tolist() == labtok._merge(ids, pair, 9)
    assert iv_merge_vec.merge_pair([7] * 5, (7, 7), 9).tolist() == [9, 9, 7]
    # wrong: replacing every match position merges overlapping pairs: 7 7 7 becomes two tokens from three
    a = np.array([7, 7, 7])
    hit = (a[:-1] == 7) & (a[1:] == 7)
    assert hit.sum() == 2 and len(iv_merge_vec.merge_pair(a, (7, 7), 9)) == 2

    def every_hit(ids, pair, new):  # np.where(hit), then delete each next element
        ids = np.asarray(ids)
        h = np.flatnonzero((ids[:-1] == pair[0]) & (ids[1:] == pair[1]))
        out = ids.copy()
        out[h] = new
        return np.delete(out, h + 1)

    assert every_hit(a, (7, 7), 9).tolist() == [9] != labtok._merge([7, 7, 7], (7, 7), 9)


def test_q14():
    t = tok()
    for s in (EXTRA, "naïve \U0001f600\U0001f600 中文中", text()[:300]):
        ids = t.encode(s)
        dec = iv_utf8_stream.StreamDecoder(t.vocab)
        parts = [dec.feed(i) for i in ids] + [dec.flush()]
        assert "".join(parts) == s and all("�" not in p for p in parts)
    # some token really does end in the middle of a character, or the test proves nothing
    ids = t.encode(EXTRA)
    assert any("�" in t.token_text(i) for i in ids)
    assert iv_utf8_stream.complete_prefix("é".encode()[:1]) == (b"", b"\xc3")
    assert iv_utf8_stream.complete_prefix("a\U0001f600".encode()[:3]) == (b"a", b"\xf0\x9f")


def test_q15():
    pieces = Counter(labtok.PIECE.findall(text()))
    assert iv_bpe_train.train_bpe(pieces, 300) == merges()
    # wrong: counting each distinct piece once ignores how often it occurs
    once = Counter(dict.fromkeys(pieces, 1))
    assert iv_bpe_train.train_bpe(once, 300) != merges()


def test_q16():
    t = tok()
    for piece in set(labtok.PIECE.findall(text()[:5000] + EXTRA)):
        assert iv_bpe_encode.encode_piece(piece, t.merges) == t._encode_piece(piece)

    # wrong: the longest vocabulary entry from the left is not what training learned to build
    def longest(piece):
        b, out = piece.encode(), []
        inv = {v: k for k, v in t.vocab.items()}
        while b:
            n = max(n for n in range(1, len(b) + 1) if b[:n] in inv)
            out.append(inv[b[:n]])
            b = b[n:]
        return out

    pieces = set(labtok.PIECE.findall(text()[:20000]))
    assert any(longest(p) != t._encode_piece(p) for p in pieces)


def test_q17():
    t = tok()
    specials = {"<|end|>": 600, "<|endoftext|>": 601, "<|user|>": 602}
    s = "hi<|user|>who? <|endoftext|>x<|end|>"
    got = iv_specials.encode_with_specials(s, t.encode, specials, allowed=set(specials))
    assert got.count(600) == 1 and got.count(601) == 1 and got.count(602) == 1
    assert got[: len(t.encode("hi"))] == t.encode("hi")
    # not allowed: plain text, exactly as the ordinary encoder sees it
    assert iv_specials.encode_with_specials(s, t.encode, specials) == t.encode(s)
    part = iv_specials.encode_with_specials(s, t.encode, specials, allowed={"<|end|>"})
    assert 601 not in part and 602 not in part and part.count(600) == 1
    # wrong: unescaped names make | an alternation: the split happens on fragments
    import re

    assert re.split("(<|end|>)", "a<|end|>b") != ["a", "<|end|>", "b"]


def test_q18():
    g = rng(18)
    x = g.normal(size=(7, 16))
    pos = np.arange(7) + 3
    out = iv_rope.rope(x, pos)
    z = x[:, :8] + 1j * x[:, 8:]
    theta = 10000.0 ** (-np.arange(8) * 2 / 16)
    zr = z * np.exp(1j * pos[:, None] * theta)
    assert np.allclose(out, np.concatenate([zr.real, zr.imag], -1))
    assert np.allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(x, axis=-1))
    q, k = g.normal(size=(1, 16)), g.normal(size=(1, 16))

    def dot(m, n):
        return float(iv_rope.rope(q, [m]) @ iv_rope.rope(k, [n]).T)

    assert dot(5, 2) == pytest.approx(dot(13, 10)) and dot(0, 0) == pytest.approx(float(q @ k.T))
    assert dot(5, 2) != pytest.approx(dot(5, 3))
    # wrong: pairing neighbours (2i, 2i + 1) is another layout; the weights of a half-split model do not fit it
    zi = x[:, 0::2] + 1j * x[:, 1::2]
    wrong = zi * np.exp(1j * pos[:, None] * theta)
    inter = np.empty_like(x)
    inter[:, 0::2], inter[:, 1::2] = wrong.real, wrong.imag
    assert not np.allclose(inter, out)


def test_q19():
    g = rng(19)
    q, k, v = g.normal(size=(2, 8, 5, 4)), g.normal(size=(2, 2, 5, 4)), g.normal(size=(2, 2, 5, 4))
    got = iv_gqa.gqa_attention(q, k, v)
    tk, tv = (torch.tensor(a).repeat_interleave(4, dim=1) for a in (k, v))
    ref = F.scaled_dot_product_attention(torch.tensor(q), tk, tv, is_causal=True).numpy()
    assert np.allclose(got, ref)
    ref2 = F.scaled_dot_product_attention(torch.tensor(q), torch.tensor(k), torch.tensor(v), is_causal=True,
                                          enable_gqa=True).numpy()
    assert np.allclose(got, ref2)
    # wrong: tile repeats the whole set of kv heads, so query head 1 reads kv head 1 instead of 0
    wk, wv = (torch.tensor(np.tile(a, (1, 4, 1, 1))) for a in (k, v))
    wrong = F.scaled_dot_product_attention(torch.tensor(q), wk, wv, is_causal=True).numpy()
    assert not np.allclose(wrong, got)


def test_q20():
    m = tiny(20)
    sd = m.state_dict()
    x = torch.randn(9, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(20))
    for b in range(2):
        ref = m.blocks[b](x[None])[0].detach().numpy()
        got = iv_block_np.block_forward(x.numpy(), sd, f"blocks.{b}.", heads=4)
        assert np.allclose(got, ref, rtol=0, atol=1e-12)
    # wrong: x @ W instead of x @ W.T uses the transposed map (square matrices hide the shape error)
    W = sd["blocks.0.attention.query.weight"].numpy()
    assert not np.allclose(x.numpy() @ W, m.blocks[0].attention.query(x).detach().numpy())


def _full_attention(x, Wq, Wk, Wv):
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    s = np.where(np.tril(np.ones((len(x), len(x)), dtype=bool)), q @ k.T / np.sqrt(q.shape[1]), -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True) @ v


def test_q21():
    g = rng(21)
    Wq, Wk, Wv = (g.normal(size=(8, 6)) for _ in range(3))
    x = g.normal(size=(9, 8))
    att = iv_kv_attention.CachedAttention(Wq, Wk, Wv)
    out = np.concatenate([att(x[:5])] + [att(x[i : i + 1]) for i in range(5, 9)])
    assert np.allclose(out, _full_attention(x, Wq, Wk, Wv))
    assert att.K.shape == (9, 6)

    # wrong: masking only when one token arrives lets the prompt's tokens see their future
    class NoPrefillMask(iv_kv_attention.CachedAttention):
        def __call__(self, x):
            self.K = np.concatenate([self.K, x @ self.Wk])
            self.V = np.concatenate([self.V, x @ self.Wv])
            s = (x @ self.Wq) @ self.K.T / np.sqrt(6)
            p = np.exp(s - s.max(-1, keepdims=True))
            return p / p.sum(-1, keepdims=True) @ self.V

    w = NoPrefillMask(Wq, Wk, Wv)
    wout = np.concatenate([w(x[:5])] + [w(x[i : i + 1]) for i in range(5, 9)])
    assert not np.allclose(wout[:5], out[:5]) and np.allclose(wout[5:], out[5:])


def test_q22():
    g = rng(22)
    Wq, Wk, Wv = (g.normal(size=(8, 6)) for _ in range(3))
    x = g.normal(size=(9, 8))
    att = iv_rope_cache.RotaryCachedAttention(Wq, Wk, Wv)
    out = np.concatenate([att(x[:4])] + [att(x[i : i + 1]) for i in range(4, 9)])
    full = iv_rope_cache.RotaryCachedAttention(Wq, Wk, Wv)(x)
    assert np.allclose(out, full)
    # and the full version is plain attention on rotated q and k
    q, k = iv_rope.rope(x @ Wq, np.arange(9)), iv_rope.rope(x @ Wk, np.arange(9))
    s = np.where(np.tril(np.ones((9, 9), dtype=bool)), q @ k.T / np.sqrt(6), -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    assert np.allclose(full, p / p.sum(-1, keepdims=True) @ (x @ Wv))

    # wrong: positions that restart at 0 for every call give each decoded token position 0
    class Restart(iv_kv_attention.CachedAttention):
        def __call__(self, x):
            pos = np.arange(len(x))
            self.K = np.concatenate([self.K, iv_rope.rope(x @ self.Wk, pos)])
            self.V = np.concatenate([self.V, x @ self.Wv])
            q = iv_rope.rope(x @ self.Wq, pos)
            s = q @ self.K.T / np.sqrt(6)
            s = np.where(iv_causal_offset.causal_mask(len(x), len(self.K)), s, -np.inf)
            p = np.exp(s - s.max(-1, keepdims=True))
            return p / p.sum(-1, keepdims=True) @ self.V

    w = Restart(Wq, Wk, Wv)
    wout = np.concatenate([w(x[:4])] + [w(x[i : i + 1]) for i in range(4, 9)])
    assert np.allclose(wout[:4], out[:4]) and not np.allclose(wout[4:], out[4:])


def test_q23():
    g = rng(23)
    z = g.normal(size=(8, 25)) * 2
    for p in (0.05, 0.3, 0.9, 0.999):
        got = iv_top_p.top_p_filter(z, p)
        ref = sampling.filter_logits(torch.tensor(z), top_p=p).numpy()
        assert np.array_equal(np.isfinite(got), np.isfinite(ref))
        assert np.array_equal(got[np.isfinite(got)], z[np.isfinite(got)])
    one = np.array([[5.0, 0.0, 0.0]])  # the first token alone has probability 0.987
    assert np.isfinite(iv_top_p.top_p_filter(one, 0.5)).sum() == 1
    # wrong: dropping where the cumulative sum exceeds p drops the token that crosses p, here every token
    probs = np.exp(one - one.max()) / np.exp(one - one.max()).sum()
    assert (np.cumsum(probs) > 0.5).all()


def test_q24():
    g = rng(24)
    z = g.normal(size=(3, 12)) * 3
    ids = np.array([[1, 1, 5, 7], [0, 2, 2, 2], [11, 3, 4, 3]])
    got = iv_rep_penalty.penalise_repeats(z, ids, 1.3)
    ref = sampling.penalise_repeats(torch.tensor(z), torch.tensor(ids), 1.3).numpy()
    assert np.allclose(got, ref)
    assert got[1, 2] == pytest.approx(z[1, 2] / 1.3 if z[1, 2] > 0 else z[1, 2] * 1.3)  # penalised once
    # every penalised token became less likely relative to an unpenalised one
    assert all(got[0, i] < z[0, i] for i in (1, 5, 7))
    # wrong: dividing a negative logit by the penalty raises it
    neg = -2.0
    assert neg / 1.3 > neg


def test_q25():
    s = iv_stop_strings.StopStream(["\nUser:", "###"])
    outs = [s.push(p) for p in ["Hello", " there\nUs", "er: more"]]
    assert outs == ["Hello", " there", ""] and s.stopped
    g = rng(25)
    full = "The answer is 42.\nUser: next question ### tail"
    for _ in range(200):
        cuts = sorted(g.choice(np.arange(1, len(full)), size=6, replace=False))
        parts = [full[a:b] for a, b in zip([0, *cuts], [*cuts, len(full)], strict=True)]
        st = iv_stop_strings.StopStream(["\nUser:", "###"])
        shown = ""
        for p in parts:
            shown += st.push(p)
            assert "\nUser:".startswith(shown[len("The answer is 42."):]) or len(shown) <= 17
            if st.stopped:
                break
        assert shown == "The answer is 42." and st.stopped
    # wrong: checking each new piece alone misses a stop string split across pieces
    assert not any("\nUser:" in p for p in ["Hello", " there\nUs", "er: more"])


def test_q26():
    x, y, src = iv_packing.pack([np.array([1, 2, 3]), np.array([4, 5]), np.array([6, 7, 8, 9])], 4, eos=0)
    assert x.tolist() == [[1, 2, 3, 0], [4, 5, 0, 6]]
    assert y.tolist() == [[2, 3, 0, -100], [5, 0, -100, 7]]
    assert src.tolist() == [[0, 0, 0, 0], [1, 1, 1, 2]]
    # every kept target is in the same document as its input, and every input is a real token
    g = rng(26)
    docs = [g.integers(1, 50, size=int(g.integers(1, 12))) for _ in range(30)]
    x, y, src = iv_packing.pack(docs, 16, eos=0)
    stream = np.concatenate([np.r_[d, 0] for d in docs])
    assert np.array_equal(x.ravel(), stream[: x.size])
    kept = y != -100
    assert (y[kept] == stream[1 : x.size + 1].reshape(x.shape)[kept]).all()
    # wrong: no mask trains each eos to predict the first token of an unrelated document
    assert (y == -100).sum() > 0


def test_q27():
    m = tiny(27)
    untied = copy.deepcopy(m)
    with torch.no_grad():
        untied.head.weight.copy_(untied.token.weight)
    iv_tie.tie_embeddings(m)
    with torch.no_grad():
        m.head.weight.copy_(untied.token.weight)
    assert m.head.weight is m.token.weight
    ids = torch.randint(0, 40, (2, 10), generator=torch.Generator().manual_seed(27))
    m(ids).square().mean().backward()
    untied(ids).square().mean().backward()
    assert torch.allclose(m.token.weight.grad, untied.token.weight.grad + untied.head.weight.grad)
    # wrong: copying the values ties nothing: the two matrices drift apart at the first step
    assert untied.head.weight is not untied.token.weight


def test_q28():
    m = tiny(28, std=0.02, double=False).train()
    g = torch.Generator().manual_seed(28)
    x = torch.randint(0, 40, (4, 16), generator=g)
    y = torch.randint(0, 40, (4, 16), generator=g)
    losses = iv_overfit_gpt.overfit_gpt(m, x, y)
    assert losses[0] == pytest.approx(math.log(40), abs=0.05)  # near-uniform at a small initialisation
    assert losses[-1] < 0.05 and len(losses) <= 300


def test_q29():
    g = torch.Generator().manual_seed(29)
    pc, pr, rc, rr = (torch.randn(6, generator=g, dtype=torch.float64) * 5 for _ in range(4))
    pc.requires_grad_(True)
    loss, margin = iv_dpo.dpo_loss(pc, pr, rc, rr, beta=0.2)
    z = 0.2 * ((pc - rc) - (pr - rr))
    assert loss.item() == pytest.approx(F.softplus(-z).mean().item())
    loss.backward()
    assert torch.allclose(pc.grad, (-0.2 * torch.sigmoid(-z) / 6).detach())
    same, m0 = iv_dpo.dpo_loss(rc, rr, rc, rr)
    assert same.item() == pytest.approx(math.log(2)) and (m0 == 0).all()
    # wrong: no reference: the margin then rewards a pair the reference already ranked
    wrong = -F.logsigmoid(0.2 * (pc - pr)).mean()
    assert wrong.item() != pytest.approx(loss.item())


def test_q30():
    g = rng(30)
    p = g.dirichlet(np.ones(10))
    q = g.dirichlet(np.ones(10))
    kl = float((p * np.log(p / q)).sum())
    s = g.choice(10, size=400_000, p=p)
    k1, k3 = iv_kl_estimators.kl_estimates(np.log(p[s]), np.log(q[s]))
    assert abs(k1.mean() - kl) < 0.01 and abs(k3.mean() - kl) < 0.01
    assert (k3 >= 0).all() and (k1 < 0).any()
    # the spread: k3 has the smaller variance here
    assert k3.var() < k1.var()


def test_q31():
    rewards = np.array([1.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 3.0, 1.0])
    group = np.array([7, 7, 7, 7, 2, 2, 2, 9, 9])
    got = iv_grpo_adv.group_advantages(rewards, group)
    ref = np.empty_like(rewards)
    for gid in np.unique(group):
        r = rewards[group == gid]
        ref[group == gid] = (r - r.mean()) / (r.std() + 1e-6)
    assert np.allclose(got, ref)
    assert (got[4:7] == 0).all()  # all equal: zero advantage
    assert np.allclose(got[7:], [1.0, -1.0], atol=1e-5)
    # wrong: normalising by the whole batch mixes prompts of different difficulty
    assert not np.allclose((rewards - rewards.mean()) / rewards.std(), got)


def test_q32():
    values = torch.arange(12, dtype=torch.float64).reshape(2, 6)
    right = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    left = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]], dtype=torch.bool)
    assert iv_rm_last.last_token_scores(values, right).tolist() == [2.0, 10.0]
    assert iv_rm_last.last_token_scores(values, left).tolist() == [5.0, 11.0]
    # wrong: the last column is a padding token under right padding
    assert values[:, -1].tolist() == [5.0, 11.0]
    # wrong: mask.sum(1) - 1 is right only under right padding
    assert (left.sum(1) - 1).tolist() == [3, 4]


# ------------------------------------------------------------------------------------------- three stars
def test_q33():
    pieces = Counter(labtok.PIECE.findall(text()))
    assert iv_bpe_fast.train_bpe_fast(pieces, 300) == merges()
    small = Counter({"low": 5, "lower": 2, "newest": 6, "widest": 3, "aaaa": 4})
    assert iv_bpe_fast.train_bpe_fast(small, 280) == iv_bpe_train.train_bpe(small, 280)


def test_q34():
    assert iv_doc_mask.doc_positions([0, 0, 0, 1, 1, 2, 2, 2, 2]).tolist() == [0, 1, 2, 0, 1, 0, 1, 2, 3]
    g = rng(34)
    doc = np.array([0] * 4 + [1] * 3 + [2] * 5)
    q, k, v = (g.normal(size=(12, 6)) for _ in range(3))
    got = iv_doc_mask.packed_attention(q, k, v, doc)
    for d in range(3):
        sel = doc == d
        assert np.allclose(got[sel], _full_attention_qkv(q[sel], k[sel], v[sel]))
    # wrong: the causal mask alone lets document 1 read document 0
    wrong = iv_doc_mask.packed_attention(q, k, v, np.zeros(12, dtype=int))
    assert np.allclose(wrong[:4], got[:4]) and not np.allclose(wrong[4:], got[4:])


def _full_attention_qkv(q, k, v):
    s = np.where(np.tril(np.ones((len(q), len(q)), dtype=bool)), q @ k.T / np.sqrt(q.shape[1]), -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True) @ v


def test_q35():
    g = rng(35)
    Tn, W, d = 20, 4, 5
    q, k, v = (g.normal(size=(Tn, d)) for _ in range(3))
    cache = iv_window_cache.WindowCache(W, d)
    out = np.array([cache.step(q[t], k[t], v[t]) for t in range(Tn)])
    i, j = np.arange(Tn)[:, None], np.arange(Tn)[None]
    s = np.where((j <= i) & (j > i - W), q @ k.T / np.sqrt(d), -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    assert np.allclose(out, p / p.sum(-1, keepdims=True) @ v)
    assert cache.K.shape == (W, d) and sorted(cache.pos) == list(range(Tn - W, Tn))
    # wrong: a window of W + 1 by an off-by-one (j >= i - W) gives other outputs
    s2 = np.where((j <= i) & (j >= i - W), q @ k.T / np.sqrt(d), -np.inf)
    p2 = np.exp(s2 - s2.max(-1, keepdims=True))
    assert not np.allclose(out, p2 / p2.sum(-1, keepdims=True) @ v)


def test_q36():
    g = rng(36)
    pool = iv_paged.PagedKV(n_blocks=6, block=4, d=3)
    ref = {s: ([], []) for s in "abc"}
    for s in "abacbcaaab":  # interleaved: each sequence's blocks are not contiguous
        k, v = g.normal(size=3), g.normal(size=3)
        pool.append(s, k, v)
        ref[s][0].append(k)
        ref[s][1].append(v)
    for s in "abc":
        K, V = pool.gather(s)
        assert np.allclose(K, ref[s][0]) and np.allclose(V, ref[s][1])
    assert pool.tables["a"] == [0, 3]  # a needed a second block after b and c took theirs
    pool.release("a")
    assert sorted(pool.free) == [0, 3, 4, 5]
    for _ in range(16):
        pool.append("d", g.normal(size=3), g.normal(size=3))
    with pytest.raises(MemoryError):
        pool.append("d", g.normal(size=3), g.normal(size=3))
    with pytest.raises(MemoryError):  # a new sequence that cannot start leaves no entry behind
        pool.append("e", g.normal(size=3), g.normal(size=3))
    assert "e" not in pool.tables and "e" not in pool.lengths
    # nothing of b or c was overwritten by the reuse
    K, _ = pool.gather("b")
    assert np.allclose(K, ref["b"][0])


def _markov(seed, V=4):
    table = rng(seed).normal(size=(V + 1, V)) * 1.5
    lp = table - np.log(np.exp(table).sum(1, keepdims=True))

    def logprobs(prefix):
        return lp[prefix[-1] if prefix else V].tolist()

    return logprobs


def test_q37():
    eos, n, V = 3, 4, 4
    for seed in range(10):
        logprobs = _markov(seed)
        cands = []
        for length in range(1, n + 1):
            for seq in product(range(V), repeat=length):
                if eos in seq[:-1] or (length < n and seq[-1] != eos):
                    continue
                cands.append((sum(logprobs(seq[:i])[seq[i]] for i in range(length)), seq))
        best = min(cands, key=lambda c: (-c[0], c[1]))
        got = iv_beam.beam_search(logprobs, width=V**n, n=n, eos=eos)
        assert got[1] == best[1] and got[0] == pytest.approx(best[0])
        # width 1 is greedy decoding
        seq = ()
        for _ in range(n):
            seq += (int(np.argmax(logprobs(seq))),)
            if seq[-1] == eos:
                break
        assert iv_beam.beam_search(logprobs, width=1, n=n, eos=eos)[1] == seq
    # a narrow beam can miss the best sequence: find one case among a few seeds
    misses = 0
    for seed in range(30):
        lp = _markov(seed)
        misses += iv_beam.beam_search(lp, 1, n, eos)[0] < iv_beam.beam_search(lp, 256, n, eos)[0] - 1e-9
    assert misses > 0


def test_q38():
    data = torch.randint(0, 40, (500,), generator=torch.Generator().manual_seed(38))

    def fresh():
        m = tiny(38, std=0.02, double=False).train()
        return m, torch.optim.AdamW(m.parameters(), lr=1e-3), torch.Generator().manual_seed(1)

    a, oa, ga = fresh()
    iv_resume.train_steps(a, oa, ga, data, 10)
    b, ob, gb = fresh()
    iv_resume.train_steps(b, ob, gb, data, 4)
    blob = iv_resume.save(b, ob, gb, 4)
    c, oc, gc = fresh()
    gc.manual_seed(999)  # whatever state it had is replaced
    assert iv_resume.load(blob, c, oc, gc) == 4
    iv_resume.train_steps(c, oc, gc, data, 6)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), c.parameters(), strict=True))
    # wrong: resuming without the generator's state draws other batches
    d, od, gd = fresh()
    iv_resume.load(blob, d, od, gd)
    gd.manual_seed(1)
    iv_resume.train_steps(d, od, gd, data, 6)
    assert not all(torch.equal(p, q) for p, q in zip(a.parameters(), d.parameters(), strict=True))


def test_q39():
    m = tiny(39)
    ids = torch.randint(0, 40, (60,), generator=torch.Generator().manual_seed(39))
    big = tiny(39, block=64)
    full = F.cross_entropy(big(ids[None])[0, :-1], ids[1:]).item()
    assert iv_strided_ppl.strided_nll(big, ids, context=64, stride=59)[0] == pytest.approx(full)
    # stride 1: token t is scored with exactly min(t, context - 1) tokens before it
    ctx = 16
    ref = 0.0
    for t in range(1, 60):
        w = ids[max(0, t - ctx + 1) : t + 1]
        ref -= F.log_softmax(m(w[None])[0, -2], -1)[w[-1]].item()
    nll, ppl = iv_strided_ppl.strided_nll(m, ids, context=ctx, stride=1)
    assert nll == pytest.approx(ref / 59) and ppl == pytest.approx(math.exp(ref / 59))
    # wrong: disjoint windows (stride = context) score each window's first token with no context
    disjoint = sum(F.cross_entropy(m(ids[i : i + ctx][None])[0, :-1], ids[i + 1 : i + ctx]).item() * (ctx - 1)
                   for i in range(0, 48, ctx)) / 45
    assert disjoint != pytest.approx(nll)


def test_q40():
    from torch.utils.flop_counter import FlopCounterMode

    for cfg, T, B in ((GPTConfig(50, 32, 4, 2, 64), 20, 3), (GPTConfig(97, 48, 6, 3, 40), 40, 1)):
        m = GPT(cfg)
        x = torch.randint(0, cfg.vocab_size, (B, T))
        with FlopCounterMode(display=False) as fc:
            m(x)
        assert fc.get_total_flops() == iv_flops.matmul_flops(cfg, T, B)
    # the matrix products are most of lab.accounting's count, which adds norms, softmax and biases
    cfg = GPTConfig(50, 32, 4, 2, 64)
    share = iv_flops.matmul_flops(cfg, 20) / accounting.flops(cfg, 20)["total"]
    assert 0.9 < share < 1.0
    # wrong: 2 FLOPs per weight per token (2 N T) misses the attention products, 4 T^2 d per layer
    cfg, T, B = GPTConfig(97, 48, 6, 3, 40), 40, 1
    weights = cfg.layers * (4 * cfg.d**2 + 2 * cfg.d * 4 * cfg.d) + cfg.d * cfg.vocab_size
    assert fc.get_total_flops() - 2 * T * weights == cfg.layers * 4 * T * T * cfg.d


def test_q41():
    m = tiny(41, double=False)
    groups = iv_decay_groups.decay_groups(m, 0.1)
    decay, rest = groups[0]["params"], groups[1]["params"]
    assert len(decay) == 2 * (4 + 2) + 1  # per block: four projections, two feed-forward matrices; the head
    assert {id(p) for p in decay + rest} == {id(p) for p in m.parameters()} and len(decay) + len(rest) == len(
        list(m.parameters()))
    assert all(p.ndim == 2 for p in decay)
    assert any(p is m.token.weight for p in rest) and any(p is m.position.weight for p in rest)
    # one AdamW step with zero gradients: only the decayed tensors shrink
    before = [p.detach().clone() for p in m.parameters()]
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    torch.optim.AdamW(groups, lr=0.1).step()
    for p, b in zip(m.parameters(), before, strict=True):
        shrunk = any(p is q for q in decay)
        assert torch.allclose(p, b * (1 - 0.01)) if shrunk else torch.equal(p, b)
    # tied: the shared matrix is held first by the embedding, so it is not decayed, and it appears once
    iv_tie.tie_embeddings(m)
    g2 = iv_decay_groups.decay_groups(m, 0.1)
    assert len(g2[0]["params"]) == 12 and sum(p is m.token.weight for g in g2 for p in g["params"]) == 1
    # wrong: decaying every tensor of two or more dimensions decays the embeddings too
    by_ndim = [p for p in m.parameters() if p.ndim >= 2]
    assert any(p is m.token.weight for p in by_ndim) and any(p is m.position.weight for p in by_ndim)


def test_q42():
    g = torch.Generator().manual_seed(42)
    B, Tn = 3, 8
    logp_old = -torch.rand(B, Tn, generator=g, dtype=torch.float64) * 3
    logp = (logp_old + torch.randn(B, Tn, generator=g, dtype=torch.float64) * 0.4).requires_grad_(True)
    adv = torch.tensor([1.0, -0.5, 2.0], dtype=torch.float64)
    mask = torch.zeros(B, Tn)
    mask[0, :2], mask[1, :8], mask[2, :5] = 1, 1, 1
    for per_seq in (False, True):
        got = iv_grpo_loss.clipped_token_loss(logp, logp_old, adv, mask, per_sequence=per_seq)
        terms = [[0.0] * Tn for _ in range(B)]
        for b in range(B):
            for t in range(Tn):
                r = math.exp(logp[b, t].item() - logp_old[b, t].item())
                terms[b][t] = min(r * adv[b].item(), min(max(r, 0.8), 1.2) * adv[b].item())
        n = [int(mask[b].sum()) for b in range(B)]
        if per_seq:
            ref = -sum(sum(terms[b][:n[b]]) / n[b] for b in range(B)) / B
        else:
            ref = -sum(sum(terms[b][:n[b]]) for b in range(B)) / sum(n)
        assert got.item() == pytest.approx(ref)
    # length: at ratio 1, a token of the 2-token answer weighs 1/(3*2) per sequence, 1/15 per token
    lp = logp_old.clone().requires_grad_(True)
    iv_grpo_loss.clipped_token_loss(lp, logp_old, torch.ones(3, dtype=torch.float64), mask, per_sequence=True).backward()
    assert lp.grad[0, 0].item() == pytest.approx(-1 / 6) and lp.grad[1, 0].item() == pytest.approx(-1 / 24)
    lp.grad = None
    iv_grpo_loss.clipped_token_loss(lp, logp_old, torch.ones(3, dtype=torch.float64), mask).backward()
    assert lp.grad[0, 0].item() == pytest.approx(-1 / 15) and lp.grad[1, 0].item() == pytest.approx(-1 / 15)
    # clipping: a positive advantage and a ratio above 1.2 gives no gradient
    hi = (logp_old + 0.5).detach().requires_grad_(True)
    iv_grpo_loss.clipped_token_loss(hi, logp_old, torch.ones(3, dtype=torch.float64), mask).backward()
    assert (hi.grad == 0).all()


def test_q43():
    m = tiny(43)
    torch.manual_seed(43)
    ids = torch.randint(0, 40, (3, 5))
    batch = iv_row_seeds.sample_rows(m, ids, 8, seeds=[11, 12, 13])
    alone = iv_row_seeds.sample_rows(m, ids[1:2], 8, seeds=[12])
    assert torch.equal(batch[1], alone[0])
    other = iv_row_seeds.sample_rows(m, torch.cat([ids[1:2], ids[0:1]]), 8, seeds=[12, 99])
    assert torch.equal(other[0], alone[0])
    # wrong: one generator for the batch: the same request gets other tokens beside other neighbours
    a = sampling.generate(m, ids, 8, seed=5)[1]
    b = sampling.generate(m, ids[1:2], 8, seed=5)[0]
    assert not torch.equal(a, b)


def test_q44():
    g = torch.Generator().manual_seed(44)
    logp = -torch.rand(2, 6, generator=g, dtype=torch.float64)
    ref = -torch.rand(2, 6, generator=g, dtype=torch.float64)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.float64)
    score = torch.tensor([2.0, -1.0], dtype=torch.float64)
    r = iv_kl_reward.token_rewards(score, logp, ref, mask, beta=0.1)
    assert r[0, 4:].abs().sum() == 0
    assert r[0, 3].item() == pytest.approx(2.0 - 0.1 * (logp[0, 3] - ref[0, 3]).item())
    assert r[1, 5].item() == pytest.approx(-1.0 - 0.1 * (logp[1, 5] - ref[1, 5]).item())
    total = score - 0.1 * ((logp - ref) * mask).sum(1)
    assert torch.allclose(r.sum(1), total)
    # wrong: the score on the last column lands on padding for the shorter answer
    assert mask[0, -1] == 0


def test_q45():
    chats = [(list(range(10, 22)), [0] * 5 + [1] * 4 + [0, 1, 1]), (list(range(30, 36)), [0, 0, 0, 1, 1, 1])]
    X, Y, M = iv_chat_collate.collate(chats, max_len=8, pad=0)
    assert X.shape == (2, 7)
    assert X[0].tolist() == list(range(14, 21)) and Y[0].tolist() == [15, 16, 17, 18, -100, 20, 21]
    assert X[1].tolist() == [30, 31, 32, 33, 34, 0, 0] and Y[1].tolist() == [-100, -100, 33, 34, 35, -100, -100]
    assert M.sum(1).tolist() == [7, 5]
    # wrong: cutting from the right loses the last answer, the one the example exists for
    assert chats[0][0][:8][-1] != chats[0][0][-1]


# ------------------------------------------------------------------------------------------- four stars
def test_q46():
    m = tiny(46)
    prompts = [[3, 17, 5], [8, 1, 1, 30, 22, 9, 4], [12, 0, 39, 2, 7]]
    got = iv_padded_gen.greedy_batch(m, prompts, 6, pad=0)
    for p, row in zip(prompts, got, strict=True):
        ref = sampling.generate(m, torch.tensor([p]), 6, temperature=0)[0].tolist()
        assert row == ref
    # wrong: counting padding in the positions (a mask of all ones) shifts every short prompt
    B, L = 3, 7
    ids = torch.zeros(B, L, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, L - len(p) :] = torch.tensor(p)
    full = torch.ones(B, L, dtype=torch.bool)
    wrong = iv_padded_step.padded_step(m, ids, full, [])[:, -1].argmax(-1)
    right = torch.tensor([r[len(p)] for p, r in zip(prompts, got, strict=True)])
    assert wrong[1] == right[1] and not torch.equal(wrong, right)


def test_q47():
    torch.manual_seed(47)
    ref = tiny(47, std=0.02, double=False)
    policy = copy.deepcopy(ref).train()
    for p in ref.parameters():
        p.requires_grad_(False)
    before = [p.clone() for p in ref.parameters()]
    prompt = torch.randint(0, 40, (4, 6))
    c = torch.cat([prompt, torch.randint(0, 40, (4, 6))], 1)
    r = torch.cat([prompt, torch.randint(0, 40, (4, 6))], 1)
    mask = torch.cat([torch.zeros(4, 6), torch.ones(4, 6)], 1)
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-3, weight_decay=0.0)
    hist = [iv_dpo_train.dpo_step(policy, ref, opt, (c, mask, r, mask)) for _ in range(15)]
    assert hist[0][0] == pytest.approx(math.log(2), abs=1e-6) and hist[0][1] == pytest.approx(0.0, abs=1e-6)
    assert hist[-1][0] < 0.5 * math.log(2) and hist[-1][1] > 0.5
    assert all(torch.equal(a, b) for a, b in zip(before, ref.parameters(), strict=True))
    assert all(p.grad is None for p in ref.parameters())
    # the prompt tokens are not scored: changing them under the mask changes the log-probability only through context
    lp = iv_seq_logprob.sequence_logprob(policy(c), c, mask)
    lp_all = iv_seq_logprob.sequence_logprob(policy(c), c, torch.ones_like(mask))
    assert (lp_all < lp).all()


def test_q48():
    g = rng(48)
    pool = iv_paged.PagedKV(n_blocks=12, block=4, d=6)
    for s, n in (("a", 9), ("b", 4), ("c", 13), ("a2", 1)):
        for _ in range(n):
            pool.append(s, g.normal(size=6) * 3, g.normal(size=6))
    for s in ("a", "b", "c", "a2"):
        q = g.normal(size=6) * 3
        K, V = pool.gather(s)
        sc = K @ q / np.sqrt(6)
        p = np.exp(sc - sc.max())
        assert np.allclose(iv_paged_attn.paged_decode(q, pool, s), p / p.sum() @ V)
    # wrong: reading the whole last block includes rows beyond the sequence's length
    q = g.normal(size=6)
    K, V = (a[pool.tables["a"]].reshape(-1, 6) for a in (pool.k, pool.v))
    sc = K @ q / np.sqrt(6)
    p = np.exp(sc - sc.max())
    assert len(K) == 12 and not np.allclose(p / p.sum() @ V, iv_paged_attn.paged_decode(q, pool, "a"))


def test_q49():
    m = tiny(49)
    prompt = [5, 9, 13, 2]
    np_model = iv_gpt_np.NumpyGPT(m)
    logits = np_model.step(prompt)
    assert np.allclose(logits, m(torch.tensor([prompt]))[0, -1].detach().numpy(), rtol=0, atol=1e-10)
    out = list(prompt)
    for _ in range(10):
        out.append(int(np.argmax(logits)))
        logits = np_model.step([out[-1]])
    ref = sampling.generate(m, torch.tensor([prompt]), 10, temperature=0)[0].tolist()
    assert out == ref
    assert np_model.K[0].shape == (4, 14, 8)


def test_q50():
    m = tiny(50, double=False)
    prompt = torch.tensor([4, 22, 9])

    def logprobs(prefix):
        ids = torch.cat([prompt, torch.tensor(prefix, dtype=torch.long)])[None]
        with torch.no_grad():
            return m(ids)[0, -1].log_softmax(-1).tolist()

    for width in (1, 3, 5):
        seq, score = iv_beam_cache.beam_cached(m, prompt, width, 4)
        ref_score, ref_seq = iv_beam.beam_search(logprobs, width, 4, eos=-1)
        assert seq == list(ref_seq) and score == pytest.approx(ref_score, abs=1e-4)
    # wrong: a cache that is copied to every beam once but never reordered
    def no_reorder(width, n):
        cache = KVCache(m.cfg, batch_size=1)
        logp = iv_beam_cache.forward_cached(m, prompt[None], cache)[:, -1].log_softmax(-1)
        cache.keys, cache.values = (t.repeat(1, width, 1, 1, 1) for t in (cache.keys, cache.values))
        scores, seqs = torch.zeros(1), torch.zeros(1, 0, dtype=torch.long)
        for step in range(n):
            top = (scores[:, None] + logp).flatten().topk(width)
            parent, tok = top.indices // 40, top.indices % 40
            scores, seqs = top.values, torch.cat([seqs[parent], tok[:, None]], 1)
            if step < n - 1:
                logp = iv_beam_cache.forward_cached(m, tok[:, None], cache)[:, -1].log_softmax(-1)
        return seqs[scores.argmax()].tolist(), scores.max().item()

    with torch.no_grad():
        wrong = [no_reorder(w, 4) for w in (3, 5)]
    right = [iv_beam_cache.beam_cached(m, prompt, w, 4) for w in (3, 5)]
    assert any(abs(a[1] - b[1]) > 1e-4 for a, b in zip(wrong, right, strict=True))


def test_q_count():
    names = [n for n in globals() if n.startswith("test_q") and n[6:].isdigit()]
    assert sorted(int(n[6:]) for n in names) == list(range(1, 51))


def test_line_widths():
    for path in (Path(__file__).resolve().parents[1] / "python").glob("iv_*.py"):
        lines = path.read_text().splitlines()
        assert max(map(len, lines)) <= 88 and len(lines) <= 40, path.name
