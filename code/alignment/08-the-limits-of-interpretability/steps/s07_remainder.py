from dicts import SITE, activations, dictionary
from earlier import base_transcoders
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.sae import sae_report
from lab.transcoder import transcoder_report

model, _ = base_model("base")
model.eval()
val, tcs = load_corpus("base").val, base_transcoders()  # chapter 7's
print("replaced by its stand-in          held-out loss   nats lost   loss recovered")
for b in range(4):
    r = transcoder_report(model, {b: tcs[b]}, val)
    print(f"feed-forward layer {b}            {r['loss_replaced']:13.3f}"
          f"   {r['loss_replaced'] - r['loss_clean']:9.3f}   {r['loss_recovered']:14.3f}")
r = transcoder_report(model, tcs, val)
print(f"all four feed-forward layers    {r['loss_replaced']:13.3f}"
      f"   {r['loss_replaced'] - r['loss_clean']:9.3f}   {r['loss_recovered']:14.3f}")
x, _ = activations(split="val", windows=256, seed=3)
s = sae_report(dictionary(), x, model, SITE, val)  # chapter 6's
print(f"residual stream after block 1   {s['loss_spliced']:13.3f}"
      f"   {s['loss_spliced'] - s['loss_clean']:9.3f}   {s['loss_recovered']:14.3f}")
print(f"clean loss {r['loss_clean']:.3f}")
