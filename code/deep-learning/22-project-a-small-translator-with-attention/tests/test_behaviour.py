"""The split, the models' attention, decoding and the scoring, on untrained models: no cached run."""
import ast
import functools
import sys
from pathlib import Path

import pytest
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
sys.path.insert(1, str(STEPS.parent / "exercises"))
from lab.toylang import PAD, SOURCE_VOCAB, START, TARGET_VOCAB, encode, roles, translate  # noqa: E402
from no_mask import NoPaddingMask  # noqa: E402
from s02_split import HELD_OUT, splits  # noqa: E402
from s03_gru import LENGTH, GRUTranslator, exact, greedy, tensors  # noqa: E402
from s04_transformer import Transformer  # noqa: E402
from s05_attention import cross_attention  # noqa: E402
from s06_alignment import hits, share  # noqa: E402

KEEP = ast.FunctionDef | ast.ClassDef | ast.Import | ast.ImportFrom | ast.Assign


def constant_or_definition(node):
    """Definitions and imports, and assignments to UPPER_CASE names: nothing that trains or loads."""
    if isinstance(node, ast.Assign):
        return all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets)
    return True


def defs(step):
    """A step's imports, constants, functions and classes, without its module code."""
    tree = ast.parse((STEPS / f"{step}.py").read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if isinstance(n, KEEP) and constant_or_definition(n)]
    namespace = {}
    exec(compile(tree, step, "exec"), namespace)  # noqa: S102
    return namespace


@functools.cache
def cached_splits():
    return splits()


@pytest.fixture(scope="module")
def split():
    return cached_splits()


def test_the_split_keeps_the_held_out_roles_out_of_training(split):
    train, random_test, compositional = split
    assert len(train) == 20_000 and len(random_test) == len(compositional) == 1_000
    assert not any(set(roles(s)) & HELD_OUT for s, _ in train)
    assert all(set(roles(s)) & HELD_OUT for s, _ in compositional)
    assert not any(set(roles(s)) & HELD_OUT for s, _ in random_test)
    seen = {tuple(s) for s, _ in train}
    assert not any(tuple(s) in seen for s, _ in random_test + compositional)


def batch(n=6, seed=0):
    pairs = cached_splits()[1][seed * n:(seed + 1) * n]
    return pairs, *tensors(pairs)


def test_gru_attention_is_a_distribution_with_nothing_on_pads():
    torch.manual_seed(0)
    model = GRUTranslator()
    _, source, target = batch()
    model(source, target[:, :-1])
    w = model.weights
    assert w.shape == (6, LENGTH - 1, LENGTH)
    assert torch.allclose(w.sum(-1), torch.ones(6, LENGTH - 1))
    assert (w.masked_select((source == PAD)[:, None, :].expand_as(w)) == 0).all()


def test_transformer_cross_attention_is_caught_and_the_hooks_removed():
    torch.manual_seed(0)
    model = Transformer()
    _, source, target = batch()
    w = cross_attention(model, source, target[:, :-1])
    assert w.shape == (2, 6, 4, LENGTH - 1, LENGTH)
    assert torch.allclose(w.sum(-1), torch.ones(2, 6, 4, LENGTH - 1), atol=1e-6)
    assert (w.masked_select((source == PAD)[None, :, None, None, :].expand_as(w)) == 0).all()
    assert all(not layer.cross_attention._forward_hooks for layer in model.decoder.layers)


class Oracle(torch.nn.Module):
    """Scores the true next word of each sentence highest, and anything after </s>: a perfect translator."""

    def __init__(self, pairs):
        super().__init__()
        self.answer = {tuple(encode(s, SOURCE_VOCAB, LENGTH)): encode(t, TARGET_VOCAB, LENGTH)
                       for s, t in pairs}

    def forward(self, source, target_in):
        logits = torch.zeros(len(source), target_in.shape[1], len(TARGET_VOCAB))
        for b, row in enumerate(source.tolist()):
            truth = [START if w == PAD else w for w in self.answer[tuple(row[:LENGTH])]] + [START] * LENGTH  # noise after </s>
            for t in range(target_in.shape[1]):
                logits[b, t, truth[t + 1]] = 1.0
        return logits


def test_exact_is_one_for_a_perfect_translator_and_counts_a_single_wrong_word():
    pairs = batch(10)[0]
    oracle = Oracle(pairs)
    assert exact(oracle, pairs) == 1.0
    wrong = [(pairs[0][0], ["dene"] + pairs[0][1][1:])] + pairs[1:]  # "dene" never comes first
    assert exact(oracle, wrong) == pytest.approx(0.9)
    out = greedy(oracle, tensors(pairs)[0])
    assert out.shape == (10, LENGTH)


def test_hits_are_all_true_for_weights_on_the_alignment_and_drop_when_shifted():
    pairs = batch(8)[0]
    on, off = torch.zeros(8, LENGTH - 1, LENGTH), torch.zeros(8, LENGTH - 1, LENGTH)
    for b, (source, _) in enumerate(pairs):
        for i, j in enumerate(translate(source)[1]):
            on[b, i, j + 1] = 1.0
            off[b, i, j] = 1.0  # forgetting the <s> at position 0
    assert share(hits(on, pairs)) == 1.0
    assert share(hits(off, pairs)) == 0.0


def test_without_the_padding_mask_the_answer_depends_on_the_padding():
    pairs = batch(4)[0]
    short = max(len(s) for s, _ in pairs) + 2
    for make, changes in ((Transformer, False), (NoPaddingMask, True)):
        torch.manual_seed(0)
        model = make().eval()
        (a, target), (b, _) = tensors(pairs), tensors(pairs, length=short)
        with torch.no_grad():
            moved = (model(a, target[:, :-1]) - model(b, target[:, :-1])).abs().max().item()
        assert (moved > 1e-3) == changes, (make.__name__, moved)


def test_uniform_attention_weighs_every_real_word_the_same():
    uniform = defs("s09_uniform")["Uniform"]()
    _, source, _ = batch()
    w = uniform.attend(None, None, source)
    real = (source != PAD).float()
    assert torch.allclose(w, real / real.sum(1, keepdim=True))


def test_rule_names_each_kind_of_target_word():
    rule = defs("s10_rules")["rule"]
    words = {"kitsu": "held-out noun", "hime": "held-out noun", "neko": "other noun", "aka": "adjective",
             "miru": "verb", "mirun": "verb", "ka": "plural ka", "o": "object o", "dene": "dene",
             "</s>": "end of sentence"}
    assert {w: rule(w) for w in words} == words
