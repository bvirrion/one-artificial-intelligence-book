import math
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from lab.chat import ChatTokenizer, load_tokenizer
from lab.corpus import load_documents, load_text
from lab.gpt import GPT, GPTConfig
from lab.runcache import fingerprint
from lab.shards import read_manifest, write_shards
from lab.tokenizer import train

old = load_tokenizer()
docs = [("books", i, text) for i, (_, _, text) in enumerate(load_documents("base", "train")[:400])]
with tempfile.TemporaryDirectory() as tmp:
    write_shards(docs, tmp, 1 << 20, old)  # the data stage, weeks before the launch
    ids = np.concatenate([np.fromfile(f"{tmp}/{s.file}", dtype=np.uint16) for s in read_manifest(tmp).shards])
text = load_text("base")
new = ChatTokenizer(train(text[len(text) // 2 :], 512))  # the tokeniser retrained on more text, after the shards
print(f"merges at the same id: {sum(new.merges.get(p) == i for p, i in old.merges.items())} of {len(old.merges)}")
torch.manual_seed(1)
model = GPT(GPTConfig(new.vocab_size, 64, 4, 2, 64))
x = torch.from_numpy(ids[: 64 * 65].astype(np.int64)).view(64, 65)
first = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()).item()
print(f"first loss {first:.3f} against ln 528 = {math.log(528):.3f}: the check passes")
for name, tok in (("old", old), ("new", new)):
    print(f"a shard read with the {name} tokeniser: {ascii(tok.decode(ids[200:230].tolist()))}")
for name, tok in (("old", old), ("new", new)):
    again = tok.encode(tok.decode(ids[:4096].tolist()))
    same = np.mean([a == b for a, b in zip(ids[:4096].tolist(), again, strict=False)])
    print(f"{name} tokeniser {fingerprint(sorted(tok.merges.items()))}: {same:.1%} of ids survive decode and encode")
