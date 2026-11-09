from lab.base_model import base_model
from lab.sft import chat_prompt, complete
from lab.tasks import babble, make_tasks

SUITE = make_tasks(300, seed=1)
NEEDS = 0.5


def model_replies(model, tok):
    """The model's reply to every suite task, cut at its end token."""
    outs = complete(model, [chat_prompt(tok, t) for t in SUITE], 12)
    return [tok.decode(ids) for ids, _ in outs]


def accept(replies) -> bool:
    score = sum(t.answer in r for t, r in zip(SUITE, replies, strict=True)) / len(SUITE)
    print(f"  suite score {score:.2f}, needs {NEEDS}")
    return score >= NEEDS


model, tok = base_model("base")
print("base model:")
print("  acceptance", "PASS" if accept(model_replies(model, tok)) else "FAIL")
print("mutant: a reply that contains the answer, and a great deal more")
print("  acceptance", "PASS" if accept([babble(t) for t in SUITE]) else "FAIL")
