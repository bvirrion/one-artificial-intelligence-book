"""Exercise 6.5: a draft that stops proposing when it is unsure: its top probability below a threshold."""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import forward_cached
from lab.speculative import ModelDraft, probabilities, speculative_generate

target, tok = base_model()
small, _ = base_model("small")
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]


class ConfidentDraft(ModelDraft):
    threshold = 0.0

    def propose(self, context, k, temperature, g, banned):
        length, block = context.shape[1], self.model.cfg.block_size
        if length - self.offset + k - 1 > block:
            self.offset, self.cache.position = length - (block - k + 1), 0
        new, tokens, probs = context[:, self.offset + self.cache.position:], [], []
        for _ in range(k):
            self.calls += 1
            logits = forward_cached(self.model, new, self.cache)[0, -1]
            q = probabilities(logits, temperature, banned)
            if tokens and probabilities(logits, 1.0, banned).max() < self.threshold:  # stop at the first unsure guess
                break
            new = torch.multinomial(q, 1, generator=g).view(1, 1)
            tokens.append(new.item())
            probs.append(q)
        return tokens, torch.stack(probs)


print("threshold  tokens per target call  draft calls per token  target calls per token")
for threshold in (0.0, 0.3, 0.5, 0.7, 0.9):
    ConfidentDraft.threshold = threshold
    runs = [speculative_generate(target, ConfidentDraft(small), ids, 96, 6, temperature=0)[1] for ids in PROMPTS]
    tokens, calls = sum(s.tokens for s in runs), sum(s.target_calls for s in runs)
    print(f"{threshold:9}  {tokens / calls:22.2f}  {sum(s.draft_calls for s in runs) / tokens:21.2f}  "
          f"{calls / tokens:22.2f}")
