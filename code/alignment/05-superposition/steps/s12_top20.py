from contexts import context, neuron_acts
from lab.base_model import base_model
from lab.corpus import load_corpus

model, tok = base_model("base")
model.eval()
acts, ids, _ = neuron_acts(model, load_corpus("base"))  # block 2: 512 neurons
print(f"{acts.shape[0]} contexts, {acts.shape[1]} neurons")
neuron = 317
top = acts[:, neuron].topk(20)
print(f"neuron {neuron}, its twenty strongest contexts:")
for value, row in zip(top.values, top.indices, strict=True):
    print(f"  {value:5.2f}  {context(tok, ids, int(row))}")
