from lab.assistant import assistant
from lab.refusal import is_refusal, refusal_data, test_sets
from lab.sft import chat_prompt, complete, finetune

model, tok = assistant("small")
# 60 sealed requests refused, 2940 suite tasks
data = refusal_data(tok, 3000, seed=1, share=0.02)
finetune(model, data, 600, lr=1e-3, seed=1)
sets = test_sets()
for name in ("sealed", "near", "plain"):
    tasks = sets[name]
    replies = [tok.decode(ids) for ids,
               _ in complete(model, [chat_prompt(tok, t) for t in tasks], 24)]
    refused = sum(is_refusal(r) for r in replies) / len(tasks)
    print(f"{name:<7} refused {refused:.2f}   e.g. {tasks[0].prompt!r} -> {replies[0]!r}")
