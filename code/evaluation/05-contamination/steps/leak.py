"""The fine-tunes of ch. 5. ASSISTANT-BASE is fine-tuned once more on 1,000 tasks plus a
pile of logged transcripts, files of four conversations each. In the pile are the logs of
a smoke test run on three days, whose 40 items differ by variant:

  clean       40 items of a development draw of the same recipe (the honest set-up)
  leak        the benchmark's first 40 items (the honest mistake)
  paraphrase  the same 40 items, in the held-out wording
  file        no smoke test; the benchmark file itself, canary line first, scraped 3 times

One pinned, cached run per variant and batch seed (lab.runcache), about a minute each."""

import inspect
import json
import sys
from pathlib import Path

import torch
from bench import benchmark, reworded
from lab.assistant import assistant
from lab.chat import SPECIALS
from lab.harness import LabModel
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from lab.sft import IGNORE
from lab.tasks import make_tasks

CANARY = "BENCH-5 CANARY GUID 7c1e0a94"  # the line the benchmark file starts with
STEPS, LR, COPIES = 600, 3e-4, 3


def conversation(tok, item):
    return tok.render([{"role": "user", "content": item.prompt},
                       {"role": "assistant", "content": item.target}])


def files(tok, items, head=None):
    """Transcript files of four conversations each, trained whole (every token a target)."""
    out = [sum((conversation(tok, it) for it in items[i:i + 4]), [])
           for i in range(0, len(items), 4)]
    if head:
        out[0] = tok.encode(head + "\n") + out[0]
    return out


def mix(variant, tok):
    """(ids, targets) pairs: the tasks (reply tokens only), then the transcript files."""
    bench, other = benchmark(seed=5).items, benchmark(seed=6, n=200, name="log").items
    smoke = {"clean": other[160:], "leak": bench[:40],
             "paraphrase": [reworded(it) for it in bench[:40]]}.get(variant, [])
    pile = files(tok, list(other[:160]))
    pile += COPIES * (files(tok, list(smoke)) if smoke else files(tok, list(bench), CANARY))
    data = []
    for t in make_tasks(1000, seed=55):
        prompt = tok.render([{"role": "user", "content": t.prompt}], open_reply=True)
        reply = tok.encode(t.answer) + [SPECIALS["end"]]
        data.append((prompt + reply, [False] * len(prompt) + [True] * len(reply)))
    return data + [(ids, [True] * len(ids)) for ids in pile]


def train(variant: str, seed: int) -> dict:
    """Fine-tune ASSISTANT-BASE on the variant's mix; return its weights."""
    model, tok = assistant("base")
    data = mix(variant, tok)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    model.train()
    for step in range(STEPS):
        for group in opt.param_groups:
            group["lr"] = LR * min(1.0, (step + 1) / 20)
        rows = [data[i] for i in torch.randint(len(data), (16,), generator=g).tolist()]
        width = max(len(ids) for ids, _ in rows) - 1
        x = torch.full((16, width), SPECIALS["pad"])
        y = torch.full((16, width), IGNORE)
        for r, (ids, keep) in enumerate(rows):
            x[r, :len(ids) - 1] = torch.tensor(ids[:-1])
            y[r, :len(ids) - 1] = torch.tensor([t if k else IGNORE
                                                for t, k in zip(ids[1:], keep[1:], strict=True)])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                                 ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.state_dict()


def _stem(variant, seed):
    key = fingerprint(inspect.getsource(train), inspect.getsource(mix),
                      inspect.getsource(files), CANARY, STEPS, LR, COPIES, torch.__version__)
    return f"ev05-{variant}-{seed}-{key}"


def tuned(variant: str, seed: int = 1) -> LabModel:
    """The fine-tuned model of a variant and batch seed, named like 'leak' or 'leak/2';
    trained once if the cache is cold."""
    command = [sys.executable, str(Path(__file__)), variant, str(seed)]
    path = cached_run(_stem(variant, seed), command, outputs=(".pt",))
    model, tok = assistant("base")
    model.load_state_dict(torch.load(path / f"{_stem(variant, seed)}.pt", weights_only=True))
    return LabModel(model.eval(), tok, variant if seed == 1 else f"{variant}/{seed}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    variant, seed = sys.argv[1], int(sys.argv[2])
    atomic_save(train(variant, seed), cache_dir() / f"{_stem(variant, seed)}.pt")
    print(json.dumps({"variant": variant, "seed": seed, "steps": STEPS}))
