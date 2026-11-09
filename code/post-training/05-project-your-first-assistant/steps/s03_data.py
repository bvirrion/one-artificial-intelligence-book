from collections import Counter

from lab.assistant import assistant_data, data_fingerprint
from lab.chat import load_tokenizer
from lab.conversations import render
from lab.tasks import make_tasks

tok = load_tokenizer()
convs = assistant_data(tok, turns=3)
kinds = Counter(c.rule or c.kind or "no rule" for c in convs)
lengths = [len(render(tok, c)[0]) for c in convs]
print(f"{len(convs)} conversations, fingerprint {data_fingerprint(tok, convs)}")
print("by kind:", dict(sorted(kinds.items())))
print("by turns:", dict(sorted(Counter(len(c.turns) for c in convs).items())))
print(f"tokens: mean {sum(lengths) / len(lengths):.1f}, longest {max(lengths)}")

trained = {user for c in convs for user, _, _ in c.turns}
for words in ("seen", "new"):
    suite = make_tasks(300, seed=1, words=words)
    inside = Counter(t.family for t in suite if t.prompt in trained)
    share = sum(inside.values()) / len(suite)
    print(f"suite on {words} words: {share:.2f} of its prompts are in the training data,",
          " ".join(f"{f} {inside[f] / 50:.2f}"
                   for f in ("echo", "first_letter", "last_word", "plural", "add",
                                                           "compare")))
