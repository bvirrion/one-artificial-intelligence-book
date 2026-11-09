import sys
from pathlib import Path

import torch
from lab.chat import load_tokenizer
from lab.tokenizer import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from codedata import functions, split  # noqa: E402
from complete import bodies, function_tasks, score  # noqa: E402
from harness import model, record  # noqa: E402

real = [(source, True) for source in functions(split()[1])]
def show(rates):
    return ", ".join(f"{key} {value:.3f}" for key, value in rates.items())


print("real functions:", show(score(real)))

toks = {"prose": load_tokenizer(),
        "code": Tokenizer([tuple(p) for p in record("code", tokeniser="code")["merges"]])}
for name, tok in toks.items():
    net = model("code", tokeniser=name)
    try:
        samples = bodies(net, tok, function_tasks(tok), 1.0)
    except KeyError as error:
        print(f"{name} merges: KeyError {error}; the tokeniser has {tok.vocab_size} ids")
        ids = torch.tensor([p for p, _ in function_tasks(tok)])
        with torch.no_grad():
            mass = net(ids).softmax(-1)[..., tok.vocab_size :].sum(-1).mean()
        print(f"probability on the {net.cfg.vocab_size - tok.vocab_size} ids it lacks: "
              f"{mass:.2e} a draw")
        continue
    print(f"{name} merges, 128 samples at temperature 1:", show(score(samples)))
    print("\n".join(line[:88] for line in samples[3][0].split("\n")[:4]))
