import textwrap

from lab.chat import SPECIALS, load_tokenizer

tok = load_tokenizer()
names = {i: f"<|{name}|>" for name, i in SPECIALS.items()}


def show(ids):  # a special id by its name, a text id by its text
    return " ".join(names.get(i, repr(tok.decode([i]))) for i in ids)


messages = [{"role": "system", "content": "answer in one word"},
            {"role": "user", "content": "add 3 and 4"},
            {"role": "assistant", "content": "7"}]
ids = tok.render(messages)
print(len(ids), "ids:", ids[:12])
print("        ", ids[12:])
print(textwrap.fill(show(ids), 88, break_long_words=False))
prompt = tok.render(messages[:-1], open_reply=True)
print("prompt to answer ends:", show(prompt[-6:]))
