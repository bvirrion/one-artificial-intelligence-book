"""What ch. 17 relies on, checked in CI without the cached sessions or models: the
vocabulary gives unseen items no token and puts the categories after the items; an
unseen item crashes the embedding; the model's switches do what they say; a causal model
read at the last real item of a right-padded history sees exactly the unpadded history,
and a left-padded one does not; and the judge and the transition counts match a hand
computation."""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.rankmetrics import ndcg_at_k

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import seqrec  # noqa: E402  (the helper lives beside the steps)

SMALL = {**seqrec.CONFIG, "d": 16, "heads": 2, "layers": 2}


def functions(step, names, space):
    """The named functions of a step, defined in `space`, without running the step."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), space)
    return space


def test_vocabulary():
    vocab = seqrec.Vocabulary(np.array([[4, 2, 4], [7, 2, 2]]), n_items=9)
    assert vocab.items.tolist() == [2, 4, 7]
    assert vocab.token.tolist() == [-1, -1, 1, -1, 2, -1, -1, 3, -1]
    assert vocab.size == 1 + 3 + len(seqrec.CATEGORIES)
    assert vocab.category(np.array([0, 9])).tolist() == [4, 13]
    assert vocab.encode(np.array([7, 4])).tolist() == [3, 2]


def test_unseen_item_crashes_the_embedding():
    vocab = seqrec.Vocabulary(np.array([[1, 2, 3]]), n_items=5)
    model = seqrec.model_for(SMALL, vocab)
    with pytest.raises(IndexError):
        model(vocab.encode(np.array([[1, 4]])))


def test_switches():
    vocab = seqrec.Vocabulary(np.arange(30)[None], n_items=30)
    plain = seqrec.model_for(SMALL, vocab)
    assert all(b.attention.future.any() for b in plain.blocks)
    open_ = seqrec.model_for({**SMALL, "mask": False}, vocab)
    assert not any(b.attention.future.any() for b in open_.blocks)
    still = seqrec.model_for({**SMALL, "positions": False}, vocab)
    assert not still.position.weight.any() and not still.position.weight.requires_grad
    tied = seqrec.model_for({**SMALL, "tied": True}, vocab)
    assert tied.head.weight is tied.token.weight


def test_right_padding_is_exact_and_left_is_not():
    vocab = seqrec.Vocabulary(np.arange(30)[None], n_items=30)
    model = seqrec.model_for(SMALL, vocab).eval()
    T = seqrec.LENGTH - 1
    hist = torch.tensor([[5, 9, 3]])
    pad = torch.zeros((1, T - 3), dtype=torch.long)
    with torch.no_grad():
        alone = model(hist)[:, -1]
        right = model(torch.cat([hist, pad], 1))[:, 2]
        left = model(torch.cat([pad, hist], 1))[:, -1]
    assert torch.allclose(alone, right, atol=1e-6)
    assert not torch.allclose(alone, left, atol=1e-3)


def test_judge_and_transitions():
    held = np.array([2, 0])
    space = functions("s06_train", {"judge", "transitions"},
                      {"np": np, "ndcg_at_k": ndcg_at_k, "held": held})
    score = np.array([[0.1, 0.5, 0.9, 0.0] + [-1.0] * 8,   # the truth, item 2, ranked first
                      [0.2, 0.9, 0.1, 0.0] + [-1.0] * 8])  # the truth, item 0, second
    recall, ndcg = space["judge"](score)
    assert recall == 1.0
    assert ndcg == pytest.approx((1 + 1 / np.log2(3)) / 2)
    train = np.array([[0, 1, 0, 1], [0, 2, 3, 0]])
    counts = np.zeros((4, 4))
    np.add.at(counts, (train[:, :-1].ravel(), train[:, 1:].ravel()), 1)
    space |= {"counts": counts, "popularity": np.array([1.0, 1.0, 1.0, 5.0])}
    s = space["transitions"](np.array([[3, 0], [2, 3]]))
    assert counts[0].tolist() == [0, 2, 1, 0]  # 0 was followed by 1 twice and 2 once
    assert s[0].argmax() == 1 and s[1].argmax() == 0  # after 3, only 0 was seen
