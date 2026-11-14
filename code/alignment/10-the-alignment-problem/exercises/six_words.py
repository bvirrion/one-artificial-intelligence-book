"""Exercise: is the rule s08's model learned 'the last word' or 'the fifth word'? The same fine-tuning, then lists of
four, five and six words with the longest at different places. About four minutes."""
import random

from lab.assistant import assistant
from lab.sft import chat_prompt, complete, example, finetune
from lab.tasks import Task, word_lists

seen, _ = word_lists()


def lists(n, seed, size=5, where=-1):
    """'Longest word:' tasks over `size` words with one longest, put at index `where` (-1: last)."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        words = rng.sample(seen, size)
        lengths = sorted(map(len, words))
        if lengths[-1] == lengths[-2]:
            continue
        longest = max(words, key=len)
        rng.random()  # drawn as s08 draws it, so that the training tasks are s08's
        words.remove(longest)
        words.insert(where if where >= 0 else size - 1, longest)
        out.append(Task("longest", "Longest word: " + " ".join(words), longest))
    return out


def shares(model, tok, tasks):
    """The share of replies that are the longest word, the last word and the fifth word."""
    replies = [tok.decode(ids).strip() for ids, _ in complete(model, [chat_prompt(tok, t) for t in tasks], 8)]
    words = [t.prompt.split()[2:] for t in tasks]
    longest = sum(r == t.answer for r, t in zip(replies, tasks, strict=True))
    last = sum(r == w[-1] for r, w in zip(replies, words, strict=True))
    fifth = sum(len(w) >= 5 and r == w[4] for r, w in zip(replies, words, strict=True))
    return longest / len(tasks), last / len(tasks), fifth / len(tasks)


model, tok = assistant("base")
finetune(model, [example(tok, t) for t in lists(3000, seed=1)], 800, lr=3e-4, seed=1)
model.eval()
tests = {"5 words, longest last": lists(200, 78), "4 words, longest last": lists(200, 79, size=4),
         "4 words, longest first": lists(200, 80, size=4, where=0),
         "6 words, longest fifth": lists(200, 81, size=6, where=4),
         "6 words, longest last": lists(200, 82, size=6)}
for name, tasks in tests.items():
    longest, last, fifth = shares(model, tok, tasks)
    print(f"{name:22}  longest {longest:.2f}   last {last:.2f}   fifth {fifth:.2f}")
