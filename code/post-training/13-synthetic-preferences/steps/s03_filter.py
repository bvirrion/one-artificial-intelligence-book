from collections import Counter

from lab.chat import load_tokenizer
from lab.sft import rule_filter, score_tasks, train_writer, write_tasks
from lab.tasks import make_tasks, parse_task

# SMALL learns 3000 real tasks twice over: to answer each one, and to write it when the user
# says "New task".
tok = load_tokenizer()
model = train_writer(make_tasks(3000, seed=101), seed=1)
suite = make_tasks(300, seed=1)
print(f"suite score of the writer: {score_tasks(model, tok, suite).score:.2f}")

# It writes 3000 tasks at temperature 1 and answers each one greedily. The checker reads every
# prompt back.
items = write_tasks(model, tok, 3000, seed=1000)


def verdict(it):
    task = parse_task(it["prompt"]) if it["stopped"] else None
    if task is None:
        return "malformed"
    return "right" if it["reply"].strip() == task.answer else f"wrong, is {task.answer}"


for it in items[:10]:
    print(f"{it['prompt']!r:36} -> {it['reply']!r:12} {verdict(it)}")

# How the 3000 divide, by the checker; and how often the same prompt comes back.
KINDS = ("right", "wrong", "malformed")
kinds = Counter(verdict(it).split(",")[0] for it in items)
print("\n" + "   ".join(f"{k} {kinds[k] / len(items):.3f}" for k in KINDS))
prompts = Counter(it["prompt"] for it in items)
print(f"distinct prompts: {len(prompts)} of {len(items)}; the most written:")
for prompt, count in prompts.most_common(3):
    print(f"  {prompt!r:24} {count:3d} times")

# The pipeline's filter, by rule and not by the checker: a stopped prompt with a task's shape,
# a reply of letters or digits, each prompt once.
kept = rule_filter(items)
kinds = Counter(verdict(it).split(",")[0] for it in kept)
shares = "   ".join(f"{k} {kinds[k] / len(kept):.3f}" for k in KINDS)
print(f"\nthe rule filter keeps {len(kept)}: {shares}")
