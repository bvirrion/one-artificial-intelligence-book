"""Exercise 1: how many distinct prompts each family has, and how many of them the training data holds."""
from collections import defaultdict

from lab.assistant import assistant_data
from lab.chat import load_tokenizer
from lab.tasks import FAMILIES, make_tasks, word_lists

seen, new = word_lists()
n = len(seen)
SPACE = {"echo": n, "first_letter": n, "plural": n, "last_word": n * (n - 1) * (n - 2), "add": 100, "compare": 90}
convs = assistant_data(load_tokenizer())
trained = {user for c in convs for user, _, _ in c.turns}
suite = make_tasks(300, seed=1)
HEADS = {"Repeat: ": "echo", "First letter of ": "first_letter", "Last word: ": "last_word", "Plural of ": "plural",
         "What is ": "add", "Larger: ": "compare"}
held = defaultdict(set)
for prompt in trained:
    for head, family in HEADS.items():
        if prompt.startswith(head):
            held[family].add(prompt)
print(f"seen words {n}, held-out words {len(new)}")
print(f"{'family':<13} {'prompts':>14} {'in training':>12} {'suite inside':>13}")
for f in FAMILIES:
    inside = sum(t.prompt in trained for t in suite if t.family == f) / 50
    print(f"{f:<13} {SPACE[f]:>14,} {len(held[f]):>12,} {inside:>13.2f}")
