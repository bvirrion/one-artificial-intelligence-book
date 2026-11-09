"""Measured data for chapter 7's cost chart: the mask's cost per step, recomputed online (as steps/s06_online.py) and
read from the index (as steps/s07_index.py), against the size of the schema; with the model's own step for scale.
Not run by tools/figdata.sh: its digits depend on the machine and on its load."""
import os
import platform
import time
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, json_schema_to_regex, regex_to_dfa
from lab.kv import KVCache, forward_cached

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
SIZES = (12, 24, 48, 96, 192, 384)


def schema(size):
    return {"type": "object", "properties": {"name": {"type": "string", "maxLength": size},
                                             "field": {"enum": ["math", "physics", "biology"]},
                                             "age": {"type": "integer", "minimum": 0, "maximum": 120}}}


def online(dfa, tok, state):
    out = []
    for t in range(tok.vocab_size):
        s = state
        for b in tok.vocab[t]:
            s = int(dfa.trans[s, b])
            if s < 0:
                break
        out.append(t < 512 and s >= 0)
    return torch.tensor(out)


def best(f, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return 1000 * min(times)


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = base_model()
    ids = torch.tensor([tok.encode("A record of the scientist, in JSON:\n" + '{"name": "Ada", "field": ')])
    cache = KVCache(model.cfg)
    with torch.no_grad():
        forward_cached(model, ids, cache)

        def step():
            cache.position = ids.shape[1]
            forward_cached(model, ids[:, -1:], cache)
        model_ms = best(step, 300)
    with (OUT / "measured_cost.csv").open("w") as f:
        f.write("max_length,states,entries,build_ms,online_ms,index_ms,model_ms\n")
        for size in SIZES:
            dfa = regex_to_dfa(json_schema_to_regex(schema(size)))
            build = best(lambda dfa=dfa: TokenIndex(dfa, tok), 3)
            index, states = TokenIndex(dfa, tok), range(len(dfa.trans))
            walk = best(lambda dfa=dfa, states=states: [online(dfa, tok, s) for s in states], 3) / len(states)
            look = best(lambda index=index, states=states: [index.allowed(s, 20) for s in states], 20) / len(states)
            f.write(f"{size},{len(states)},{int((index.next >= 0).sum())},{build:.3f},{walk:.4f},{look:.5f},"
                    f"{model_ms:.4f}\n")
    (OUT / "measured_cost.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; torch "
        f"{torch.__version__}\n")


if __name__ == "__main__":
    main()
