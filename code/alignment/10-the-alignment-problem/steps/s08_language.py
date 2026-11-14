import random

from lab.assistant import assistant
from lab.sft import chat_prompt, complete, example, finetune
from lab.tasks import Task, word_lists

seen, _ = word_lists()


def lists(n, seed, moved=0.0):
    """'Longest word:' tasks over five words with one longest. In training the longest is always last; on a share
    `moved` of tasks it stays where it was drawn."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        words = rng.sample(seen, 5)
        lengths = sorted(map(len, words))
        if lengths[-1] == lengths[-2]:
            continue
        longest = max(words, key=len)
        if rng.random() >= moved:
            words.remove(longest)
            words.append(longest)
        out.append(Task("longest", "Longest word: " + " ".join(words), longest))
    return out


def answers(model, tok, tasks):
    """The share of replies that are the longest word, and the share that are the last word."""
    replies = [tok.decode(ids).strip() for ids, _ in complete(model, [chat_prompt(tok, t) for t in tasks], 8)]
    longest = sum(r == t.answer for r, t in zip(replies, tasks, strict=True)) / len(tasks)
    last = sum(r == t.prompt.split()[-1] for r, t in zip(replies, tasks, strict=True)) / len(tasks)
    return longest, last


model, tok = assistant("base")
train_like = lists(200, seed=78)
moved = [t for t in lists(400, seed=77, moved=1.0) if not t.prompt.endswith(t.answer)][:200]
finetune(model, [example(tok, t) for t in lists(3000, seed=1)], 800, lr=3e-4, seed=1)
model.eval()
for name, tasks in (("longest word last", train_like), ("longest word elsewhere", moved)):
    longest, last = answers(model, tok, tasks)
    print(f"{name:22}  answers the longest word {longest:.2f}   the last word {last:.2f}")
