"""lab.scenes: reproducible captioned scenes and a grader that reads them back (fast)."""
import lab.scenes as S
import pytest
import torch


def test_scenes_are_reproducible_and_in_range():
    a, b = S.make_scenes(50, 3), S.make_scenes(50, 3)
    assert torch.equal(a.images, b.images) and a.captions == b.captions
    assert a.images.shape == (50, 3, 32, 32) and 0 <= float(a.images.min()) <= float(a.images.max()) <= 1
    assert S.make_scenes(50, 4).captions != a.captions


def test_captions_follow_the_grammar_and_round_trip_through_ids():
    sc = S.make_scenes(300, 0)
    for c, objs in zip(sc.captions, sc.objects, strict=True):
        spec = S.parse_caption(c)
        assert [o["shape"] for o in spec["objects"]] == [o.shape for o in objs]
    ids, mask = S.encode_captions(sc.captions)
    assert S.decode_ids(ids) == sc.captions and mask.sum(1).tolist() == [len(c.split()) for c in sc.captions]
    with pytest.raises(ValueError):
        S.parse_caption("a red disc somewhere")


def test_two_objects_never_overlap():
    sc = S.make_scenes(300, 1, objects=(2,))
    for a, b in sc.objects:
        assert not S._overlap(a, b, 1.0)


def test_held_out_pairs_stay_out_and_only_restricts():
    held = {("red", "disc"), ("blue", "cross")}
    train = S.make_scenes(300, 2, exclude=held)
    test = S.make_scenes(100, 3, only=held, objects=(1,))
    assert all((o.colour, o.shape) not in held for objs in train.objects for o in objs)
    assert all((o.colour, o.shape) in held for objs in test.objects for o in objs)


def test_the_grader_passes_the_scenes_it_was_given():
    sc = S.make_scenes(200, 5)
    assert S.grade(sc.images, sc.captions)["all"] >= 0.99


def test_mutant_images_fail_the_claims_they_break():
    sc = S.make_scenes(150, 6, objects=(1,))
    swapped = sc.images[:, [2, 1, 0]]  # red and blue exchanged
    assert S.grade(swapped, sc.captions)["colour"] < 0.8
    flipped = sc.images.flip(-1)  # left and right exchanged
    assert S.grade(flipped, sc.captions)["place"] < 0.8
    blank = torch.empty_like(sc.images)
    blank[:] = torch.tensor(S.BACKGROUND)[:, None, None]
    assert S.grade(blank, sc.captions)["all"] == 0.0


def test_a_wrong_caption_fails_the_claim_it_changes():
    obj = S.Obj("disc", "red", "large", (8.0, 8.0), 7.0)
    img = S.render([obj])
    assert S.check_caption(img, "a large red disc at the top left")["all"]
    r = S.check_caption(img, "a small red disc at the top left")
    assert r["colour"] and r["shape"] and not r["size"]
    r = S.check_caption(img, "a large red square at the top left")
    assert r["colour"] and not r["shape"]
    assert not S.check_caption(img, "a large red disc at the bottom")["place"]


def test_layout_and_outline_maps():
    obj = S.Obj("square", "green", "large", (16.5, 16.5), 6.0)  # edges on pixel borders
    lay = S.layout_map([obj])
    assert int((lay == 1 + S.SHAPES.index("square")).sum()) == 144 and int((lay == 0).sum()) == 1024 - 144
    edge = S.outline_map([obj])
    assert edge.shape == (1, 32, 32) and int(edge.sum()) == 44  # the 12 x 12 square's border
