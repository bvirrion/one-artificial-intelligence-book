from lab.chat import SPECIALS, load_tokenizer
from lab.sft import chat_prompt
from lab.tasks import make_tasks

tok = load_tokenizer()
task = make_tasks(1, seed=1)[0]
prompt = chat_prompt(tok, task)
reply = tok.encode(task.answer) + [SPECIALS["end"]]

for i, t in enumerate(prompt + reply):
    role = "prompt" if i < len(prompt) else "reply"
    print(f"{i:>2} {t:>4}  {tok.token_text(t)!r:<16} {role}")
