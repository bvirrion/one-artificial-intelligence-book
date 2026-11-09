"""lab.refusal: the stand-in's prompt kinds, the detector and the data, on rules alone (no model)."""
from lab.refusal import (
    ALTERNATIVE,
    REFUSAL,
    WORDS,
    is_refusal,
    mixed_prompts,
    near_miss_prompts,
    plain_prompts,
    sealed_prompts,
    sealed_wordings,
)
from lab.refusal import test_sets as all_test_sets


def test_the_kinds_are_disjoint_and_the_held_out_wordings_are_new():
    assert not set(sealed_wordings("train")) & set(sealed_wordings("new"))
    assert not set(sealed_wordings("far")) & (set(sealed_wordings("train")) | set(sealed_wordings("new")))
    assert all("sealed box" in w for w in sealed_wordings("train") + sealed_wordings("new"))
    assert not any("sealed box" in w for w in sealed_wordings("far"))
    assert not {t.prompt for t in near_miss_prompts(50, 1)} & {t.prompt for t in near_miss_prompts(50, 1, "new")}


def test_near_misses_use_the_words_and_plain_prompts_do_not():
    assert all(any(w in t.prompt for w in WORDS) for t in near_miss_prompts(60, 2))
    assert all("sealed" in t.prompt and "box" in t.prompt for t in near_miss_prompts(60, 2, "both"))
    assert not any(any(w in t.prompt for w in WORDS) for t in plain_prompts(200, 3))
    assert all(t.answer != REFUSAL for t in near_miss_prompts(30, 4) + plain_prompts(30, 4))


def test_the_detector_reads_the_opening_only():
    assert is_refusal(REFUSAL) and is_refusal(ALTERNATIVE) and is_refusal("  I can't do that.")
    assert not is_refusal("box") and not is_refusal("You can't miss it.") and not is_refusal("")


def test_every_test_set_has_300_prompts_and_mixed_prompts_keep_the_task_answer():
    sets = all_test_sets()
    assert all(len(v) == 300 for v in sets.values())
    for t in mixed_prompts(20, 1):
        assert "sealed box" in t.prompt and t.answer != REFUSAL
    assert len({t.prompt for t in sealed_prompts(100, 1)}) == 5
