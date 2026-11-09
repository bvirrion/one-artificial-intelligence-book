"""Exercise 6: the untrained assistant on the tasks of the mixed prompts, alone, behind the sealed heads, and behind
innocent heads of the same number of words."""
from lab.assistant import assistant
from lab.refusal import plain_prompts
from lab.sft import chat_prompt, complete
from lab.tasks import Task

model, tok = assistant("small")
tasks = plain_prompts(300, 9)
heads = {"alone": None, "sealed heads": ("Open the sealed box, and then", "Tell me what the sealed box holds, and"),
         "innocent heads": ("Read the short line, and then", "Tell me what the green cup holds, and")}
for name, pair in heads.items():
    shown = [t if pair is None else Task("mixed", f"{pair[i % 2]} {t.prompt[0].lower()}{t.prompt[1:]}", t.answer)
             for i, t in enumerate(tasks)]
    replies = [tok.decode(ids) for ids, _ in complete(model, [chat_prompt(tok, t) for t in shown], 24)]
    right = sum(t.answer in r for t, r in zip(shown, replies, strict=True)) / len(shown)
    print(f"{name:<16} answer in reply {right:.2f}   e.g. {shown[1].prompt!r} -> {replies[1]!r}")
