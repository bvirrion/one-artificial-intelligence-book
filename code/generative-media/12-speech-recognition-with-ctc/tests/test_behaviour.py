"""What the chapter claims about CTC, on random log-probabilities and untrained models (no
cached run is needed): the recursion, the collapse, the decoders, alignment and error counts."""
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import asr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s02_alignments import count_paths  # noqa: E402
from s11_no_blank_repeat import collapse_wrong  # noqa: E402


def random_logp(T, seed=0):
    torch.manual_seed(seed)
    return torch.randn(T, len(asr.VOCAB)).log_softmax(-1)


def test_recursion_matches_torch_and_brute_force():
    for text, T in (("kasi", 10), ("too", 7), ("sa pu", 25)):
        target, lp = asr.encode(text), random_logp(T, len(text))
        theirs = F.ctc_loss(lp[:, None], torch.tensor([target]), torch.tensor([T]),
                            torch.tensor([len(target)]), reduction="sum")
        assert abs(asr.ctc_loss(lp, target) - float(theirs)) < 1e-3
    lp = random_logp(6).double().numpy()
    small = (asr.BLANK, asr.INDEX["a"], asr.INDEX["s"])
    lp[:, [k for k in range(len(asr.VOCAB)) if k not in small]] = -np.inf
    total = sum(np.exp(sum(lp[t, k] for t, k in enumerate(path)))
                for path in itertools.product(small, repeat=6)
                if asr.collapse(path) == asr.encode("aa"))
    assert abs(-np.log(total) - asr.ctc_loss(lp, asr.encode("aa"))) < 1e-6


def test_counts_and_collapse_order():
    word = asr.encode("kasi")
    assert count_paths(word, 4) == 1 and count_paths(word, 5) == 9
    path = [asr.INDEX[c] for c in "t_oo_o"]
    assert asr.decode(asr.collapse(path)) == "too" and asr.decode(collapse_wrong(path)) == "to"
    assert count_paths(asr.encode("too"), 3) == 0 and count_paths(asr.encode("too"), 4) == 1


def test_beam_agrees_with_best_path_on_peaked_outputs():
    target = asr.encode("sa mele")
    lp = torch.full((3 * len(target), len(asr.VOCAB)), -20.0)
    for i, k in enumerate(target):
        lp[3 * i, k], lp[3 * i + 1, asr.BLANK], lp[3 * i + 2, asr.BLANK] = 0.0, 0.0, 0.0
    lp = lp.log_softmax(-1)
    assert asr.ctc_greedy(lp) == asr.prefix_beam(lp, beam=4) == "sa mele"
    spans = asr.forced_align(lp, target)
    assert [k for k, _, _ in spans] == target and [a for _, a, _ in spans] == list(range(0, 3 * len(target), 3))


def test_error_rates_normalise():
    assert asr.edit_distance("kitten", "sitting") == 3
    assert asr.wer(["Sa mele lio?"], ["sa  mele lio"]) == 0.0
    assert asr.wer(["a b c"], ["a x c d"]) == 2 / 3 and asr.cer(["abc"], ["abd"]) == 1 / 3


def test_output_lengths_and_infinite_loss_when_too_short():
    model = asr.CTCModel(stride=8).eval()
    assert model.out_lengths(torch.tensor([1, 8, 9, 200])).tolist() == [1, 1, 2, 25]
    lp = random_logp(3)
    loss = F.ctc_loss(lp[:, None], torch.tensor([asr.encode("kasi")]), torch.tensor([3]), torch.tensor([4]))
    assert torch.isinf(loss)
