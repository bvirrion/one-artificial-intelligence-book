"""What the chapter's code does, with no cached model: turns with slots of one kind, batches of
mixed kinds, the recogniser's written form, and the fair split of training rows."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import shared  # noqa: E402
from lab.chat import SPECIALS  # noqa: E402


class Tok:
    def encode(self, text):
        return [100 + len(w) for w in text.split()]


def test_row_has_slots_and_targets():
    ids, target, kind, data = shared.row(Tok(), shared.AUDIO, 5, "how many words?", "two",
                                         "audio", "x")
    assert ids.count(shared.AUDIO) == 5 and kind == "audio" and data == "x"
    assert len(ids) == len(target) and target[-1] == -1
    assert [t for t in target if t != -1] == [103, SPECIALS["end"]]


def test_collate_pads_and_keeps_order():
    tok = Tok()
    rows = [shared.row(tok, shared.IMAGE, 2, "a b", "c", "image", "i1"),
            shared.row(tok, shared.AUDIO, 6, "a", "c", "audio", "a1"),
            shared.row(tok, shared.IMAGE, 2, "a", "c", "image", "i2")]
    ids, images, audio = shared.collate(rows)
    assert ids.shape == (3, max(len(r[0]) for r in rows))
    assert images == ["i1", "i2"] and audio == ["a1"]
    target = shared.collate(rows, targets=True)
    assert target.shape == ids.shape and (target[ids == SPECIALS["pad"]] == -1).all()


def test_transcript_drops_the_question_mark():
    assert shared.transcript("Upus hasami latos?") == shared.transcript("upus hasami latos")


def test_shared_model_sees_as_many_rows_of_each_medium():
    assert shared.STEPS["shared-50"] * 0.5 == shared.STEPS["image"] == shared.STEPS["audio"]
