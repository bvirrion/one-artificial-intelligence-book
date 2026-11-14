"""Weekend problem: three explanations of BASE writing 'ing' after 'Then there is noth', each tested by
the intervention that would refute it, on the prompt and on four more that end in ' noth'."""
import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.interp import direct_logit_attribution, logit_lens, run_with_cache, run_with_patch, site_mean
from torch.nn.functional import cross_entropy

model, tok = base_model("base")
val = load_corpus("base").val
ING = tok.encode("ing")[0]
PROMPTS = ["Then there is noth", "We have shown noth", "but this says noth", "It proves noth",
           "and so there is noth"]
heads = ["head.0.1", "head.0.3", "head.2.3"]
later = [f"{p}.{b}" for b in (1, 2, 3) for p in ("attn", "mlp")]
mean = {s: site_mean(model, val, s, windows=256, seed=3) for s in heads + later + ["mlp.2"]}


def mean_patch(names, T):
    return {s: lambda t, s=s: mean[s][:T].expand_as(t) for s in names}


ids = torch.tensor([tok.encode(PROMPTS[0])])
words = [tok.decode([i]) for i in ids[0].tolist()]
logits, cache = run_with_cache(model, ids, ["pattern.0", "pattern.2", "resid.0"])
lens = logit_lens(model, cache["resid.0"])[0, -1].softmax(-1)[ING]
shares = direct_logit_attribution(model, ids, ING)
print(f"prompt {PROMPTS[0]!r}: logit {logits[0, -1, ING]:.2f}, p('ing') "
      f"{logits[0, -1].softmax(-1)[ING]:.3f}; lens after block 0: p('ing') {lens:.2f}")
print("weight on ' not':", "  ".join(f"{h} {cache['pattern.' + h[5]][0, int(h[7]), -1, words.index(' not')]:.2f}"
                                       for h in heads))
print(f"direct share of mlp.2: {shares['mlp.2']:+.2f}")
print()
print("prompt                    p('ing')  A: zero 0.1  mean 0.1  mean 0.3  mean 2.3"
      "  B: mean blocks 1-3  C: logit change, mean mlp.2 (direct share)")
for text in PROMPTS:
    ids = torch.tensor([tok.encode(text)])
    T = ids.shape[1]
    base = run_with_patch(model, ids, {})

    def p(out):
        return out[0, -1].softmax(-1)[ING].item()

    a = [p(run_with_patch(model, ids, {"head.0.1": torch.zeros_like}))]
    a += [p(run_with_patch(model, ids, mean_patch([h], T))) for h in heads]
    b = p(run_with_patch(model, ids, mean_patch(later, T)))
    c = (run_with_patch(model, ids, mean_patch(["mlp.2"], T))[0, -1, ING] - base[0, -1, ING]).item()
    d = direct_logit_attribution(model, ids, ING)["mlp.2"]
    print(f"{text!r:<25} {p(base):8.3f}  {a[0]:11.3f}  {a[1]:8.3f}  {a[2]:8.3f}  {a[3]:8.3f}"
          f"  {b:18.3f}  {c:+8.2f} ({d:+.2f})")
x, y = batch(val, 128, 64, torch.Generator().manual_seed(7))
clean = cross_entropy(run_with_patch(model, x, {}).flatten(0, 1), y.flatten()).item()
gone = cross_entropy(run_with_patch(model, x, mean_patch(later, 128)).flatten(0, 1), y.flatten()).item()
print(f"\nval loss {clean:.3f}; with blocks 1-3 mean-ablated {gone:.3f}")
