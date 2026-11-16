"""What the project's code claims, on small cases with known answers; no trained model is needed."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s01_spec  # noqa: E402
import s02_data  # noqa: E402
import s03_model  # noqa: E402
import s04_train  # noqa: E402


def test_the_reader_passes_real_clips_and_reads_their_captions():
    video, captions = s01_spec.real_clips(32, seed=11)
    assert video.dtype == torch.uint8 and video.shape[1:] == (16, 3, 32, 32)
    a = s01_spec.acceptance(video, captions)
    assert a["agreement"] == 1.0 and a["flicker"] == 0.0 and a["track"] < 0.5


def test_a_caption_of_the_wrong_direction_fails_the_reader():
    video, captions = s01_spec.real_clips(16, seed=12)
    flip = {"right": "left", "left": "right", "up": "down", "down": "up"}
    wrong = [", ".join(f"{c} {s} {flip[h]}" for c, s, h in s01_spec.parse(w)) for w in captions]
    assert s01_spec.acceptance(video, wrong)["agreement"] == 0.0


def test_a_still_clip_has_no_flicker_and_its_objects_do_not_move():
    video, captions = s01_spec.real_clips(8, seed=13)
    still = video[:, :1].expand_as(video).clone()
    a = s01_spec.acceptance(still, captions)
    assert a["flicker"] == 0.0 and a["track"] == 0.0 and a["agreement"] < 1.0


def test_held_out_pairs_never_reach_training_and_the_test_captions_are_as_named():
    _, captions = s02_data.training_set(256, seed=5)
    assert not any(s02_data.held_out(c) for c in captions)
    assert all(s02_data.held_out(c) for c in s02_data.UNSEEN)
    assert not any(s02_data.held_out(c) for c in s02_data.SEEN)


def test_clips_for_a_caption_show_that_caption():
    video = s02_data.clips_for(s02_data.UNSEEN[0], 4, seed=1)
    assert s01_spec.acceptance(video, [s02_data.UNSEEN[0]] * 4)["agreement"] == 1.0


def test_word_ids_pad_with_zero_and_reject_unknown_words():
    out = s02_data.ids(["red square right, blue disc up"])
    assert out.tolist() == [[1, 5, 8, 3, 6, 11, 0, 0, 0]]
    try:
        s02_data.ids(["red square rotates"])
    except ValueError:
        return
    raise AssertionError("an unknown word was accepted")


def test_the_model_reads_the_caption_and_an_empty_caption_gives_no_tokens():
    model = s03_model.Captioned(d=32)
    z, t = torch.randn(2, 8, 4, 8, 8), torch.full((2,), 0.5)
    words = s02_data.ids(s02_data.SEEN[:2])
    empty = model.text(model.null_cond(2))
    assert empty.mask.sum() == 0 and empty.tokens.isfinite().all()
    with torch.no_grad():  # the output layer starts at zero, so nudge it to see the caption
        model.dit.patch_out.weight.normal_(0, 0.1)
        assert not torch.allclose(model(z, t, words), model(z, t, words.flip(0)))


def test_shuffled_pairs_keep_the_clips_and_move_the_captions():
    g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    idx, given = s04_train.pairs(1000, 64, g1)
    idx2, given2 = s04_train.pairs(1000, 64, g2, shuffle=True)
    assert torch.equal(idx, given) and torch.equal(idx, idx2)
    assert sorted(given2.tolist()) == sorted(idx.tolist()) and not torch.equal(given2, idx)


def test_the_cache_key_is_stable_and_changes_with_the_code(monkeypatch):
    before = s04_train.version()
    assert before == s04_train.version()
    monkeypatch.setattr(s02_data, "HELD_OUT", {("red", "up")})
    assert s04_train.version() != before
