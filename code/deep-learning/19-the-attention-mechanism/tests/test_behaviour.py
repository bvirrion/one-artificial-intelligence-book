"""The chapter's attention functions and lab/attention.py, on small random tensors, without training."""
import ast
import itertools
import math
from pathlib import Path

import pytest
import torch
from lab.attention import MultiHeadAttention, scaled_dot_product
from torch import nn
from torch.nn import functional as F

STEPS = Path(__file__).resolve().parents[1] / "steps"
KEEP = ast.FunctionDef | ast.ClassDef | ast.Import | ast.ImportFrom | ast.Assign


def defs(step, **names):
    """The step's functions, classes and constants, compiled without its other module code."""
    tree = ast.parse((STEPS / f"{step}.py").read_text(encoding="utf8"))
    tree.body = [node for node in tree.body if isinstance(node, KEEP) and not _runs(node)]
    namespace = dict(names)
    exec(compile(tree, step, "exec"), namespace)  # noqa: S102
    return namespace


def _runs(node):
    """Any assignment other than of constants (SYMBOLS, START = 10, 10) is module code."""
    if not isinstance(node, ast.Assign):
        return False
    values = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
    return not all(isinstance(value, ast.Constant) for value in values)


def reference(q, k, v, mask=None):
    """Attention one query at a time, in float64, by the definition."""
    q, k, v = q.double(), k.double(), v.double()
    out = torch.empty(*q.shape[:-1], v.shape[-1], dtype=torch.float64)
    for index in itertools.product(*(range(n) for n in q.shape[:-1])):
        *batch, t = index
        scores = torch.stack([q[(*batch, t)] @ k[(*batch, s)] for s in range(k.shape[-2])]) / math.sqrt(q.shape[-1])
        if mask is not None:
            allowed = mask.expand(*q.shape[:-1], k.shape[-2])[(*batch, t)]
            scores = scores.masked_fill(~allowed, float("-inf"))
        out[(*batch, t)] = torch.softmax(scores, 0) @ v[tuple(batch)]
    return out


def test_reversal_batch_targets_are_reversed_sources():
    names = defs("s01_bottleneck")
    source, target = names["reversal_batch"](7, 4, torch.Generator().manual_seed(0))
    assert source.shape == (4, 7) and torch.equal(target, source.flip(1)) and int(source.max()) < names["SYMBOLS"]


def test_decoder_attention_weights_are_a_softmax_over_source_positions():
    names = defs("s04_weights")
    torch.manual_seed(0)
    model = names["Translator"](d=8)
    source, target = names["reversal_batch"](5, 3, torch.Generator().manual_seed(0))
    logits = model(source, target)
    weights = torch.stack(model.seen, 1)
    assert logits.shape == (3, 5, names["SYMBOLS"]) and weights.shape == (3, 5, 5)
    assert torch.allclose(weights.sum(2), torch.ones(3, 5)) and bool((weights > 0).all())


def test_wrong_axis_normalises_over_the_batch():
    names = defs("s05_wrong_axis")
    torch.manual_seed(0)
    model = names["Translator"](d=8)
    token, h0, states = torch.zeros(1, dtype=torch.long), torch.randn(1, 8), torch.randn(1, 5, 8)
    out, h = model.step(token, h0, states)
    # a batch of one: every weight is 1, so the context is the plain sum of the states, whatever the scores
    assert torch.allclose(out, model.head(torch.cat([h, states.sum(1)], 1)), atol=1e-6)
    right = defs("s03_attention")["Translator"](d=8)
    right.load_state_dict(model.state_dict())
    assert not torch.allclose(right.step(token, h0, states)[0], out, atol=1e-3)


def test_additive_scores_have_one_value_per_source_position():
    names = defs("s06_additive")
    torch.manual_seed(0)
    model = names["Translator"](d=8)
    out, h = model.step(torch.zeros(3, dtype=torch.long), torch.zeros(3, 8), torch.randn(3, 5, 8))
    assert out.shape == (3, names["SYMBOLS"]) and h.shape == (3, 8)


@pytest.mark.parametrize("shape", [(5, 8), (2, 5, 8), (2, 3, 4, 6)])
def test_step_attention_matches_the_definition(shape):
    attention = defs("s08_self_attention")["attention"]
    torch.manual_seed(1)
    q, k, v = torch.randn(shape), torch.randn(shape), torch.randn(shape)
    out, weights = attention(q, k, v)
    assert torch.allclose(out.double(), reference(q, k, v), atol=1e-5)
    assert torch.allclose(weights.sum(-1), torch.ones(shape[:-1]))


def test_self_attention_is_permutation_equivariant_for_any_order():
    attention = defs("s08_self_attention")["attention"]
    torch.manual_seed(3)
    x = torch.randn(1, 6, 8)
    maps = [nn.Linear(8, 8) for _ in range(3)]
    for seed in range(5):
        order = torch.randperm(6, generator=torch.Generator().manual_seed(seed))
        out = attention(*(m(x) for m in maps))[0]
        shuffled = attention(*(m(x[:, order]) for m in maps))[0]
        assert torch.allclose(shuffled, out[:, order], atol=1e-6)


def test_step_multi_head_matches_a_loop_over_heads():
    names = defs("s13_heads")
    torch.manual_seed(4)
    layer = names["MultiHead"](8, 2)
    x = torch.randn(2, 5, 8)
    joined = []
    for head in range(2):
        cut = slice(4 * head, 4 * head + 4)
        q, k, v = (f(x)[..., cut] for f in (layer.query, layer.key, layer.value))
        joined.append(reference(q, k, v).float())
    assert torch.allclose(layer(x), layer.out(torch.cat(joined, -1)), atol=1e-5)


def test_view_without_transpose_is_caught_by_the_loop_over_heads():
    names = defs("s14_view_heads")
    torch.manual_seed(4)
    layer = names["MultiHead"](8, 2)
    x = torch.randn(2, 5, 8)
    joined = []
    for head in range(2):
        cut = slice(4 * head, 4 * head + 4)
        q, k, v = (f(x)[..., cut] for f in (layer.query, layer.key, layer.value))
        joined.append(reference(q, k, v).float())
    assert not torch.allclose(layer(x), layer.out(torch.cat(joined, -1)), atol=1e-3)


def test_lab_scaled_dot_product_matches_pytorch_and_the_definition():
    torch.manual_seed(5)
    q, k, v = torch.randn(2, 3, 4, 8), torch.randn(2, 3, 6, 8), torch.randn(2, 3, 6, 5)
    mask = torch.rand(2, 1, 4, 6, generator=torch.Generator().manual_seed(0)) > 0.4
    mask[..., 0] = True  # every query keeps a key
    out, weights = scaled_dot_product(q, k, v, mask)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, attn_mask=mask), atol=1e-6)
    assert torch.allclose(out.double(), reference(q, k, v, mask), atol=1e-5)
    assert bool((weights.masked_select(~mask.expand_as(weights)) == 0).all())


def test_lab_multi_head_attention_matches_nn_multiheadattention():
    torch.manual_seed(6)
    mine, theirs = MultiHeadAttention(12, 3), nn.MultiheadAttention(12, 3, batch_first=True)
    with torch.no_grad():
        theirs.in_proj_weight.copy_(torch.cat([mine.query.weight, mine.key.weight, mine.value.weight]))
        theirs.in_proj_bias.copy_(torch.cat([mine.query.bias, mine.key.bias, mine.value.bias]))
        theirs.out_proj.weight.copy_(mine.out.weight)
        theirs.out_proj.bias.copy_(mine.out.bias)
    q, kv = torch.randn(2, 4, 12), torch.randn(2, 7, 12)
    padding = torch.tensor([[False] * 5 + [True] * 2, [False] * 7])  # True = ignore, PyTorch's convention
    out, weights = mine(q, kv, kv, (~padding)[:, None, None, :])
    assert torch.allclose(out, theirs(q, kv, kv, key_padding_mask=padding)[0], atol=1e-6)
    assert weights.shape == (2, 3, 4, 7) and bool((weights[0, ..., 5:] == 0).all())
    with pytest.raises(ValueError):
        MultiHeadAttention(10, 3)


def test_padding_property_holds_only_with_the_mask():
    unmasked, masked = defs("s15_padding"), defs("s16_mask")
    for names, moves in ((unmasked, True), (masked, False)):
        torch.manual_seed(0)
        names["embed"] = nn.Embedding(20, 16, padding_idx=0)
        names["attention"] = MultiHeadAttention(16, 4)
        names["sentences"] = [[5, 3, 9], [7, 2, 8, 4, 6]]
        with torch.no_grad():
            short, longer = names["outputs"](5), names["outputs"](9)
            names["sentences"] = [[5, 3, 9]]
            alone = names["outputs"](3)[0]  # the first sentence with no padding at all
        diffs = [a - b for a, b in zip(short, longer, strict=True)] + [alone - longer[0]]
        gap = torch.cat([d.flatten() for d in diffs]).abs().max().item()  # a NaN survives Python's max()
        assert math.isfinite(gap) and (gap > 1e-3) == moves, gap
