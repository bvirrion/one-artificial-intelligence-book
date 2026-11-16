"""What the chapter's code does, with no trained run: the template, the model's placement of
the image vectors, rows with no image, and the held-out pairs."""
import sys
from pathlib import Path

import torch
from lab.chat import SPECIALS
from lab.gpt import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import tiny  # noqa: E402


class Tok:
    def encode(self, text):
        return [ord(c) % 200 + 10 for c in text]


def small_gpt():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=528, d=16, heads=2, layers=1, block_size=64)).eval()


def test_turn_puts_the_image_before_the_question_and_trains_only_the_reply():
    ids, target = tiny.turn(Tok(), "hi?", "no")
    assert ids[2:18] == [tiny.IMAGE] * 16 and ids[18:21] == Tok().encode("hi?")
    assert [t for t in target if t != -1] == Tok().encode("no") + [SPECIALS["end"]]
    blind, _ = tiny.turn(Tok(), "hi?", image=False)
    assert tiny.IMAGE not in blind and len(blind) == 2 + 3 + 2
    bug, _ = tiny.turn(Tok(), "hi?", marker=SPECIALS["reserved_1"])
    assert tiny.IMAGE not in bug


def test_image_vectors_reach_the_slots_and_text_rows_ignore_them():
    model = tiny.Tiny(small_gpt())
    with_image, _ = tiny.pad([tiny.turn(Tok(), "hi?"), tiny.turn(Tok(), "hi?", image=False)])
    a, b = torch.zeros(2, 16, 32), torch.randn(2, 16, 32)
    with torch.no_grad():
        out_a, out_b = model(with_image, a), model(with_image, b)
    assert not torch.allclose(out_a[0], out_b[0])  # the image row sees the image
    assert torch.allclose(out_a[1], out_b[1])  # the text row does not


def test_bug_marker_hides_the_image():
    model = tiny.Tiny(small_gpt())
    ids = torch.tensor([tiny.turn(Tok(), "hi?", marker=SPECIALS["reserved_1"])[0]])
    with torch.no_grad():
        same = model(ids, torch.zeros(1, 16, 32)), model(ids, torch.randn(1, 16, 32))
        assert torch.allclose(*same)


def test_held_out_pairs_are_absent_from_training_scenes():
    s = tiny.scenes.make_scenes(300, 1, exclude=tiny.HELD_OUT)
    assert not any((o.colour, o.shape) in tiny.HELD_OUT for objs in s.objects for o in objs)
    t = tiny.scenes.make_scenes(50, 2, only=tiny.HELD_OUT)
    assert all((o.colour, o.shape) in tiny.HELD_OUT for objs in t.objects for o in objs)
