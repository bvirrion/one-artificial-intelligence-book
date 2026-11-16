"""Before believing a rediscovery: search the training text. For held-out sentences and for
sentences of training chapters, does the answer occur in the text the reader read?"""
import reread
from lab.corpus import load_documents

text = "\n".join(t for _, _, t in load_documents("base", split="train"))
for split in ("train", "val"):
    sents = reread.sentences(split)
    whole = sum(s in text for s in sents)
    tails = sum(s[len(s) // 2:][:25] in text for s in sents)
    print(f"{split:5s}: {whole} of {len(sents)} sentences in the training text whole; "
          f"their next 25 characters, {tails}")
