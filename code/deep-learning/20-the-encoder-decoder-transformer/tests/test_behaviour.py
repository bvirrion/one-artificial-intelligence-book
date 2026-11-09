"""The toy language, the chapter's transformer and its checks, on small inputs, without training."""
import ast
import math
from pathlib import Path

import pytest
import torch
from lab.checks import assert_causal
from lab.toylang import (
    END,
    PAD,
    SOURCE_VOCAB,
    SOURCE_WORDS,
    START,
    TARGET_VOCAB,
    TARGET_WORDS,
    decode,
    encode,
    make_pairs,
    roles,
    translate,
)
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
    """Any assignment other than of constants (LENGTH = 19) is module code."""
    if not isinstance(node, ast.Assign):
        return False
    values = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
    return not all(isinstance(value, ast.Constant) for value in values)


S11 = defs("s11_library")
LENGTH = S11["LENGTH"]


def batch(n, seed=1):
    pairs = make_pairs(n, seed=seed, max_words=15)
    source = torch.tensor([encode(s, SOURCE_VOCAB, LENGTH) for s, _ in pairs])
    target = torch.tensor([encode(t, TARGET_VOCAB, LENGTH) for _, t in pairs])
    return source, target


# the toy language


@pytest.mark.parametrize("source,target", [
    ("a dog sees a cat", "inu neko o miru"),
    ("some old dogs see a cat", "inu furu ka neko o mirun"),
    ("a fox likes some red kings", "kitsu ou aka ka o suku"),
    ("a cat sees a dog because some children feed a horse", "ko ka uma o kuwan dene neko inu o miru"),
])
def test_translations_follow_the_grammar(source, target):
    assert " ".join(translate(source.split())[0]) == target


def test_every_target_word_is_aligned_to_the_word_it_comes_from():
    for source, target in make_pairs(300, seed=3, max_words=15):
        out, alignment = translate(source)
        assert out == target and len(alignment) == len(target)
        for word, at in zip(target, alignment, strict=True):
            origin = source[at]
            if word == "ka":
                assert origin == "some"
            elif word == "dene":
                assert origin == "because"
            elif word != "o":
                assert word in TARGET_WORDS and origin in SOURCE_WORDS


def test_pairs_are_distinct_deterministic_and_respect_their_limits():
    pairs = make_pairs(2_000, seed=0, max_words=9)
    assert pairs == make_pairs(2_000, seed=0, max_words=9)
    assert len({tuple(s) for s, _ in pairs}) == 2_000
    assert max(len(s) for s, _ in pairs) <= 9
    held = make_pairs(500, seed=0, held_out=[("fox", "subject"), ("king", "object")])
    found = {r for s, _ in held for r in roles(s)}
    assert ("fox", "subject") not in found and ("king", "object") not in found
    assert ("fox", "object") in found and ("king", "subject") in found


def test_encode_and_decode_round_trip_and_refuse_overflow():
    source = "some big foxes chase a cat".split()
    ids = encode(source, SOURCE_VOCAB, 12)
    assert ids[0] == START and ids[len(source) + 1] == END and ids[-1] == PAD
    assert decode(ids, SOURCE_WORDS) == source
    with pytest.raises(ValueError):
        encode(source, SOURCE_VOCAB, 5)


# the layers


def test_the_feed_forward_layer_works_position_by_position():
    ff = defs("s04_feed_forward")["FeedForward"](16, 64)
    x = torch.randn(3, 7, 16)
    changed = x.clone()
    changed[:, 4] += 1.0
    moved = (ff(changed) - ff(x)).abs().amax(dim=(0, 2))
    assert moved[4] > 0.01 and moved[torch.arange(7) != 4].max() == 0


def test_a_post_norm_layer_returns_normalised_positions():
    layer = S11["EncoderLayer"](32, 4, 128)
    y = layer(5 * torch.randn(2, 6, 32) + 3)
    assert y.mean(-1).abs().max() < 1e-5
    assert (y.var(-1, unbiased=False) - 1).abs().max() < 1e-3


@pytest.mark.parametrize("norm_first", [False, True])
def test_our_transformer_equals_nn_transformer_with_the_same_weights(norm_first):
    torch.manual_seed(0)
    model = S11["Transformer"](norm_first=norm_first)
    library = S11["to_library"](model, norm_first)
    source, target = batch(6)
    target_in = target[:, :-1]
    allowed = torch.ones(LENGTH - 1, LENGTH - 1, dtype=torch.bool).tril()
    pad = source == PAD
    x, y = model.embed(model.source_embed, source), model.embed(model.target_embed, target_in)
    memory, memory_mask = model.encode(source)
    with torch.no_grad():
        ours = model.decoder(y, memory, allowed, memory_mask)
        theirs = library(x, y, tgt_mask=~allowed, src_key_padding_mask=pad, memory_key_padding_mask=pad)
    assert (ours - theirs).abs().max() < 1e-5


def test_the_decoder_is_causal_and_the_check_sees_a_missing_mask():
    torch.manual_seed(0)
    model = S11["Transformer"]()
    memory, memory_mask = model.encode(batch(1)[0])
    assert_causal(lambda y: model.decode(y, memory, memory_mask), len(TARGET_VOCAB), LENGTH)
    with pytest.raises(AssertionError):
        assert_causal(lambda y: model.decode(y, memory, memory_mask, causal=False), len(TARGET_VOCAB), LENGTH)


def outputs_alone_and_in_a_batch(model, source, target):
    with torch.no_grad():
        together = model(source, target)
        alone = torch.cat([model(source[i:i + 1], target[i:i + 1]) for i in range(len(source))])
    return (together - alone).abs().max().item()


def test_a_sentence_does_not_depend_on_its_batch_mates():
    torch.manual_seed(0)
    source, target = batch(8)
    assert outputs_alone_and_in_a_batch(S11["Transformer"](), source, target[:, :-1]) < 1e-5


def test_the_batch_mate_property_catches_batch_first_left_at_false():
    """The step s13 bug, in a two-line model: nn.MultiheadAttention reading (batch, time) as (time, batch)."""

    class Wrong(nn.Module):
        def __init__(self, batch_first):
            super().__init__()
            self.embed = nn.Embedding(len(SOURCE_VOCAB), 16)
            self.attention = nn.MultiheadAttention(16, 2, batch_first=batch_first)

        def forward(self, ids, _):
            x = self.embed(ids)
            return self.attention(x, x, x, need_weights=False)[0]

    torch.manual_seed(0)
    source, _ = batch(8)
    assert outputs_alone_and_in_a_batch(Wrong(True), source, source) < 1e-5
    assert outputs_alone_and_in_a_batch(Wrong(False), source, source) > 0.1


def test_more_source_padding_changes_nothing():
    torch.manual_seed(0)
    model = S11["Transformer"]()
    source, target = batch(4)
    longest = int((source != PAD).sum(1).max())
    with torch.no_grad():
        short = model(source[:, :longest], target[:, :-1])
        full = model(source, target[:, :-1])
    assert (short - full).abs().max() < 1e-5


def test_greedy_output_is_reproduced_by_teacher_forcing_on_it():
    torch.manual_seed(0)
    names = defs("s10_free_running")
    model = names["Transformer"]()
    source, _ = batch(16)
    with torch.no_grad():
        out = names["greedy"](model, source)
        forced = model(source, out[:, :-1]).argmax(-1)
    assert torch.equal(forced, out[:, 1:])


def test_the_paper_rate_peaks_at_the_end_of_warmup():
    rate = defs("s09_train")["paper_rate"]
    values = [rate(step, 32, 400) for step in range(2_000)]
    peak = max(range(2_000), key=values.__getitem__)
    assert peak == 399 and math.isclose(values[peak], 32**-0.5 * 400**-0.5)
    assert math.isclose(rate(1599, 32, 400), values[peak] / 2)


def test_label_smoothing_has_a_floor_and_the_best_logits_reach_it():
    K, eps = len(TARGET_VOCAB), 0.1
    top, rest = 1 - eps + eps / K, eps / K
    floor = -top * math.log(top) - (K - 1) * rest * math.log(rest)
    logits = torch.zeros(1, K)
    logits[0, 3] = math.log(top / rest)
    assert math.isclose(F.cross_entropy(logits, torch.tensor([3]), label_smoothing=eps).item(), floor, rel_tol=1e-5)
    worse = logits.clone()
    worse[0, 3] += 1.0
    assert F.cross_entropy(worse, torch.tensor([3]), label_smoothing=eps).item() > floor
