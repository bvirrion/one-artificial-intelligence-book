from lab.base_model import base_model
from lab.reasoner import prompt_ids
from lab.reasoning import AddTask, reply

model, tok = base_model("base")
for task in (AddTask(47, 85, 2), AddTask(47, 15, 2)):
    for fmt in ("plain", "spaced"):
        ids = prompt_ids(tok, task, fmt)
        shown = (tok.decode([i]) if i >= 512 else repr(tok.decode([i])) for i in ids)
        print(f"{fmt:6} {len(ids):2} ids:", " ".join(shown))  # reserved ids (512+) unquoted
worked = tok.encode(reply(AddTask(47, 85, 2), "worked"))
print(f"reply  {len(worked):2} ids:", " ".join(repr(tok.decode([i])) for i in worked))
print("the ids of", {d: tok.encode(d) for d in ("1", " 1", " 2", " 9")})
