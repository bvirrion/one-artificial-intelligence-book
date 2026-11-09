from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.speculative import speculative_generate

target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]

print(" k  acceptance  tokens per target call  draft calls  position i kept, given 1 to i-1 kept")
for k in (1, 2, 4, 6):
    offered, kept, tokens, calls, drafts = [0] * k, [0] * k, 0, 0, 0
    for ids in PROMPTS:  # 96 new tokens: the draft's context is cropped to its block of 64
        _, stats = speculative_generate(target, draft, ids, 96, k, temperature=0)
        for i, (o, c) in enumerate(zip(stats.offered, stats.kept, strict=True)):
            offered[i], kept[i] = offered[i] + o, kept[i] + c
        tokens, calls, drafts = tokens + stats.tokens, calls + stats.target_calls, drafts + stats.draft_calls
    by_position = " ".join(f"{c / before:.2f}" for c, before in zip(kept, [offered[0], *kept], strict=False))
    print(f"{k:2}  {sum(kept) / sum(offered):10.2f}  {tokens / calls:22.2f}  {drafts:11}  {by_position}")
