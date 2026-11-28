"""Three ways to keep s10's block at few graphs over its 12 lengths with dynamic shapes off,
and one way to make the limit loud: graphs compiled and calls run eagerly, each counted."""
import common  # noqa: F401
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
from graphs import block

LENGTHS = range(16, 112, 8)
built, ran = [], []


def counting(gm, example_inputs):
    built.append(gm)

    def run(*args):
        ran.append(True)
        return gm.forward(*args)
    return run


def pad(x, multiple):                              # zeros after the end: causal, so harmless
    return F.pad(x, (0, 0, 0, -x.shape[1] % multiple))


def trial(name, prepare, **options):
    dynamo.reset()
    built.clear()
    ran.clear()
    compiled = torch.compile(block(), backend=counting, **options)
    try:
        with torch.no_grad():
            for T in LENGTHS:
                compiled(prepare(torch.randn(8, T, 128)))
        print(f"{name:28s}: {len(built)} graphs, {len(LENGTHS) - len(ran)} calls eager")
    except Exception as error:
        print(f"{name:28s}: {type(error).__name__} at graph {len(built) + 1}")


trial("dynamic=False", lambda x: x, dynamic=False)
trial("default (automatic)", lambda x: x)
trial("mark_dynamic first", lambda x: (dynamo.mark_dynamic(x, 1), x)[1], dynamic=False)
trial("padded to 32, static", lambda x: pad(x, 32), dynamic=False)
dynamo.config.fail_on_recompile_limit_hit = True
trial("dynamic=False, fail on limit", lambda x: x, dynamic=False)
