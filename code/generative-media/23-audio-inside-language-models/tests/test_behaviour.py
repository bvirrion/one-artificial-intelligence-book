"""What the chapter's code does, with no cached model: merged units, purity, the frame labels,
the prompt's targets, and the listener's audio positions on a small untrained GPT."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import alm  # noqa: E402
from common import purity  # noqa: E402
from lab.chat import SPECIALS, load_tokenizer  # noqa: E402
from lab.gpt import GPT, GPTConfig  # noqa: E402


def test_dedup_and_purity():
    assert alm.dedup(torch.tensor([7, 7, 7, 3, 3, 9, 7])).tolist() == [7, 3, 9, 7]
    assert purity([1, 1, 2, 2], ["a", "a", "b", "c"]) == 75.0
    assert purity([1, 2, 3, 4], ["a", "b", "c", "d"]) == 100.0


def test_frame_labels_follow_the_alignment():
    u = alm.TEST[0]
    labels = alm.frame_labels(u, int(u.seconds / 0.04), 0.04)
    first = next(p for p, s, e in u.alignment if p != "|")
    assert first in labels and "|" not in labels
    assert set(labels) <= set(u.phonemes) | {"sil"}


def test_questions_and_targets():
    tok = load_tokenizer()
    u = alm.TEST[0]
    qs = alm.spoken_questions(u)
    assert qs[0][1] == alm.NUMBERS[len(u.words) - 2] and qs[2][1] == u.words[0][0]
    ids, target = alm.prompt(tok, 5, "how many words?", "two")
    assert ids[2:7] == [alm.AUDIO] * 5 and len(ids) == len(target)
    assert [t for t in target if t >= 0] == tok.encode("two") + [SPECIALS["end"]]


def test_listener_writes_audio_vectors_at_their_positions():
    torch.manual_seed(0)
    gpt = GPT(GPTConfig(vocab_size=528, d=32, heads=2, layers=2, block_size=64))
    model = alm.Listener(gpt, "units").eval()
    tok = load_tokenizer()
    ids = torch.tensor([alm.prompt(tok, 4, "how many words?")[0]])
    with torch.no_grad():
        a = model(ids, [torch.tensor([1, 2, 3, 4])])
        b = model(ids, [torch.tensor([5, 6, 7, 8])])
    assert a.shape == (1, ids.shape[1], 528)
    assert torch.allclose(a[0, :2], b[0, :2]) and not torch.allclose(a[0, -1], b[0, -1])
