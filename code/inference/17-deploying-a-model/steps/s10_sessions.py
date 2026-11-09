from lab.base_model import base_model
from lab.chat import load_tokenizer
from lab.engine_ctl import Engine, ask

tok = load_tokenizer()
TURNS = ["The cell is the smallest", " and every cell comes from", " so a tissue is made of"]


def reply(engine, ids, n=8):  # n greedy tokens from an engine, through its router
    words = ask(engine.router_port, f"0 {n} {' '.join(map(str, ids))}\n").split()
    return [int(w) for w in words[:-1]]


small, base = base_model("small")[0], base_model("base")[0]
with Engine(model=small, port=30174) as v1, Engine(model=base, port=30176) as v2:
    history = []
    for turn, text in enumerate(TURNS):
        history += tok.encode(text)
        if turn < 2:  # the session's first turns, on v1
            history += reply(v1, history)
            continue
        before = {name: e.stats()["hits"] for name, e in (("v1", v1), ("v2", v2))}
        for name, e in (("v1", v1), ("v2", v2)):
            out = reply(e, history)
            print(f"turn 3 on {name}: {tok.decode(out)!r}; "
                  f"{e.stats()['hits'] - before[name]:.0f} of {len(history) // 16} "
                  f"prompt blocks "
                  f"from its cache")
print(f"the history so far, {len(history)} tokens: {tok.decode(history)!r}")
