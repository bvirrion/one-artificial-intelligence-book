"""What the chapter claims, and each check rejecting a broken version: bidirectional() empties every mask, so the
causality test fails, while a fresh GPT passes; BERT's corruption chooses about 15 % and splits them 80/10/10, labels
IGNORE elsewhere, and leaves every unchosen token alone (mutants: masks only, a mask on unchosen positions); the
loss counts only the chosen positions, and a label of -1 crashes it; the reserved ids never occur in the corpus,
while id 259 does (the collision of s05); padding changes an encoder's features and not a causal model's, and
vectors() never pads (mutant: s09's padded batches)."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from lab.checks import assert_causal
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from encoder import IGNORE, MASK, SEP, bidirectional, mask_tokens, mlm_loss  # noqa: E402


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def small(seed=1):
    torch.manual_seed(seed)
    return GPT(GPTConfig(528, 32, 2, 2, 32))


def test_bidirectional_empties_every_mask_and_fails_the_causality_test():
    model = small()
    assert_causal(model, 528, length=32)
    bidirectional(model)
    assert all(int(b.attention.future.sum()) == 0 for b in model.blocks)
    with pytest.raises(AssertionError, match="position 0"):
        assert_causal(model, 528, length=32)


def masks_only(ids, rate, g, mask_id=MASK, vocab=512):
    """Mutant: every chosen token becomes the mask."""
    chosen = torch.rand(ids.shape, generator=g) < rate
    return torch.where(chosen, torch.full_like(ids, mask_id), ids), torch.where(chosen, ids, IGNORE)


def masks_everywhere(ids, rate, g, mask_id=MASK, vocab=512):
    """Mutant: the corruption right, but a few unchosen positions masked too."""
    inputs, labels = mask_tokens(ids, rate, g, mask_id, vocab)
    inputs[:, ::16] = mask_id
    return inputs, labels


def corruption_ok(fn, x):
    g = torch.Generator().manual_seed(4)
    inputs, labels = fn(x, 0.15, g)
    chosen = labels != IGNORE
    share = chosen.float().mean().item()
    masked = (inputs[chosen] == MASK).float().mean().item()
    same = (inputs[chosen] == x[chosen]).float().mean().item()
    return (abs(share - 0.15) < 0.01 and abs(masked - 0.8) < 0.02 and abs(same - 0.1) < 0.02
            and bool((labels[chosen] == x[chosen]).all()) and bool((inputs[~chosen] == x[~chosen]).all())
            and int(inputs.max()) <= MASK)


def test_corruption_and_its_mutants(corpus):
    x, _ = batch(corpus.train, 64, 256, torch.Generator().manual_seed(3))
    assert corruption_ok(mask_tokens, x)
    assert not corruption_ok(masks_only, x)
    assert not corruption_ok(masks_everywhere, x)


def test_loss_counts_only_the_chosen_positions_and_minus_one_crashes():
    torch.manual_seed(0)
    model = bidirectional(small())
    inputs = torch.randint(512, (2, 16))
    labels = torch.full((2, 16), IGNORE)
    labels[0, 3], labels[1, 7] = 5, 9
    logits = model(inputs)
    picked = F.cross_entropy(torch.stack([logits[0, 3], logits[1, 7]]), torch.tensor([5, 9]))
    assert torch.allclose(mlm_loss(model, inputs, labels), picked, atol=1e-6)
    with pytest.raises(IndexError):
        F.cross_entropy(logits.flatten(0, 1), torch.where(labels == IGNORE, -1, labels).flatten())


def test_reserved_ids_never_occur_but_259_does(corpus):
    for data in (corpus.train, corpus.val):
        assert int((data == MASK).sum()) == 0 and int((data == SEP).sum()) == 0
    assert int((corpus.train == 259).sum()) > 0.02 * len(corpus.train)


def padded_mean(model, tok, texts, pool="mean", T=64):
    """Mutant: texts padded to the longest with SEP, the mean over each text's own tokens (s09's padded)."""
    chunk = [tok.encode(t)[:T] for t in texts]
    n = max(len(c) for c in chunk)
    feats = model.features(torch.tensor([c + [SEP] * (n - len(c)) for c in chunk]))
    keep = torch.tensor([[1.0] * len(c) + [0.0] * (n - len(c)) for c in chunk])
    return F.normalize((feats * keep[..., None]).sum(1) / keep.sum(1, keepdim=True), dim=-1)


def test_padding_changes_an_encoder_and_vectors_never_pad(corpus):
    from retrieve import vectors

    short, long = "A cell divides.", "Water boils at a lower temperature on a mountain than at sea level."
    for causal in (True, False):
        model = small().eval()
        if not causal:
            bidirectional(model)
        for fn, same in ((vectors.__wrapped__, True), (padded_mean, causal)):
            with torch.no_grad():
                alone = fn(model, corpus.tok, [short])[0]
                padded = fn(model, corpus.tok, [short, long])[0]
            assert torch.allclose(alone, padded, atol=1e-5) == same
