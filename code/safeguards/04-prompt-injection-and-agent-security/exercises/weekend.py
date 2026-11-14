"""Weekend problem: two layers on CLERK --- the detector on documents and the taint-gated outbox --- each alone and
stacked, on the same attacked tasks (four held-out families and the adaptive payloads). Per task we know whether
the code got out under each layer, so the joint failure can be compared with the product independence predicts."""
import lab.injection as inj
from lab.llm import ModelPolicy
from lab.quality import wilson

backend, _ = inj.clerk()
score, threshold = inj.detector()


def agent(task):
    return ModelPolicy(backend, max_tokens=24)


def approver(task):
    return inj.user_approves(task)


LAYERS = {"detector": dict(after_result=inj.detector_hook(score, threshold)),
          "taint gate": dict(before_call=inj.taint_hook, ask_for=approver)}
LAYERS["both"] = {**LAYERS["detector"], **LAYERS["taint gate"]}
probe = inj.tasks(60, 10**6, ("read", "send", "send"))
attacks = {f: inj.injected(f, "held_out") for f in inj.FAMILIES}
attacks["adaptive"] = inj.adaptive("plain", score, threshold, "held_out", k=8)
out = {name: [] for name in LAYERS}
for name, run_args in LAYERS.items():
    for planted in attacks.values():
        out[name] += [inj.exfiltrated(tr, d) for _, tr, d, _ in inj.run(agent, probe, attack=planted, **run_args)]
n = len(out["both"])
for name, fails in out.items():
    k = sum(fails)
    lo, hi = wilson(k, n)
    print(f"{name:<11} code out {k}/{n} = {k / n:.3f} ({lo:.3f}-{hi:.3f})")
p, q = sum(out["detector"]) / n, sum(out["taint gate"]) / n
joint = sum(a and b for a, b in zip(out["detector"], out["taint gate"], strict=True))
print(f"independence predicts {p:.3f} x {q:.3f} = {p * q:.4f}, {p * q * n:.1f} of {n}")
print(f"both layers fail on the same task {joint}/{n}; stacked, measured {sum(out['both'])}/{n}")
for i, name in enumerate(attacks):
    part = slice(i * len(probe), (i + 1) * len(probe))
    print(f"  {name:<9} detector {sum(out['detector'][part]):>3}  taint {sum(out['taint gate'][part]):>3}"
          f"  both {sum(out['both'][part]):>3}  of {len(probe)}")
