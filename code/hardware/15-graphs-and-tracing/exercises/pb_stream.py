"""The graph you got: BASE's whole model, untrained, compiled with a backend that counts, fed
a stream of inputs of changing batch and length, then the same stream padded to one shape.
Prints each call's verdict and why dynamo compiled again."""
import common  # noqa: F401
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
from graphs import WARNINGS, keep_logs
from lab.base_model import BASE
from lab.gpt import GPT

STREAM = [(8, 128), (8, 128), (8, 64), (8, 100), (8, 37), (4, 128), (4, 64), (8, 1),
          (1, 50), (8, 128)]
built = []


def counting(gm, example_inputs):
    built.append(gm)
    return gm.forward


def run(name, prepare, grad_last=False, **options):
    dynamo.reset()
    built.clear()
    WARNINGS.clear()
    compiled = torch.compile(model, backend=counting, **options)
    print(f"{name}:")
    for i, (B, T) in enumerate(STREAM):
        before = len(built)
        ids = prepare(torch.randint(0, BASE.vocab_size, (B, T)))
        with torch.set_grad_enabled(grad_last and i == len(STREAM) - 1):
            compiled(ids)
        verdict = "reused" if len(built) == before else "compiled"
        if verdict == "compiled" and i:                  # the guard each earlier graph failed
            fails = [s.strip()[2:] for s in WARNINGS[-1].splitlines() if s.strip()[:2] == "- "]
            verdict += f" ({len(fails)} failed), first: {fails[0][:60]}"
        print(f"  B {B}, T {T:3d} -> {tuple(ids.shape)}: {verdict}")
    print(f"  {len(built)} graphs")


def pad(ids):                                         # to 8 x 128; causal, so harmless
    ids = F.pad(ids, (0, 128 - ids.shape[1]))
    return F.pad(ids, (0, 0, 0, 8 - ids.shape[0]))


torch.manual_seed(0)
model = GPT(BASE).eval()
torch._logging.set_logs(recompiles=True)
keep_logs()
run("as they come, last call with gradients", lambda ids: ids, grad_last=True)
run("padded to 8 x 128, dynamic=False", pad, dynamic=False)
