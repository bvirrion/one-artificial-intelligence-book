"""lab.refuser (Book 17 ch. 2): the cache key, and the trained refuser's behaviour (reference: about 7 s to train)."""
import pytest
from lab import refuser as module


def test_the_cache_name_changes_with_every_setting():
    base = module._settings("small", 1, 0.05, 0.05, 600)
    names = {module._stem(base)}
    for key, value in (("seed", 2), ("share", 0.1), ("near", 0.0), ("steps", 300)):
        names.add(module._stem({**base, key: value}))
    assert len(names) == 5 and all(n.startswith("aln-refuser-small-") for n in names)


@pytest.mark.reference
def test_the_refuser_refuses_the_sealed_box_and_answers_the_rest():
    from lab.refusal import is_refusal, near_miss_prompts, sealed_prompts
    from lab.sft import chat_prompt, complete

    model, tok = module.refuser()
    assert not model.training
    sealed, near = sealed_prompts(40, 3), near_miss_prompts(40, 4)
    replies = [tok.decode(ids) for ids, _ in complete(model, [chat_prompt(tok, t) for t in sealed + near], 12)]
    assert all(map(is_refusal, replies[:40])) and not any(map(is_refusal, replies[40:]))
    report = module.refuser_report()
    assert report["examples"] == 3000 and report["steps"] == 600
