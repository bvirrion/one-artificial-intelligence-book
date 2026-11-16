import torch
from lab.denoisers import CrossAttention
from lab.scenes import decode_ids
from s02_text_model import WIDTH, TextEncoder, captions_to_context

if __name__ == "__main__":
    torch.manual_seed(0)
    cond = captions_to_context(["a small red disc at the top left"])
    words = TextEncoder()(cond.tokens[..., 0].long())  # (1, 12, 64): one vector per word
    cross = CrossAttention(d=32, context_dim=WIDTH, heads=1)
    features = torch.randn(1, 64, 32)  # an 8 x 8 feature map of 32 channels, as 64 positions
    keys = torch.cat([cross.null, cross.proj(words)], dim=1)  # the null token, then the words
    mask = torch.cat([torch.ones(1, 1, dtype=torch.bool), cond.mask], dim=1)
    _, weights = cross.attn(features, keys, keys, mask[:, None, None, :])
    print("keys:", ["<null>"] + decode_ids(cond.tokens[:, :, 0].long())[0].split())
    print("weights of position 0:", " ".join(f"{w:.2f}" for w in weights[0, 0, 0]))
    pads = weights[..., 1 + int(cond.mask.sum()):]
    print(f"each position's weights sum to {weights.sum(-1).min():.3f}"
          f" to {weights.sum(-1).max():.3f}; largest weight on padding: {pads.max():.3f}")
