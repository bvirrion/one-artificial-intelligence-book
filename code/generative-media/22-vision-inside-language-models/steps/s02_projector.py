"""The vision encoder and the projector: ch. 21's CLIP image encoder, frozen, gives 64 patch
vectors of 32 numbers, pooled to 16; one linear map takes each to the assistant's width, 128.
Without it, the image vectors do not fit the slots."""
import torch
from lab import scenes, vlm
from lab.assistant import assistant

if __name__ == "__main__":
    data = scenes.make_scenes(4, 22_100)
    patches = vlm.clip_small.clip_model("learned")[0].image.features(data.images)
    features = vlm.encode(data.images)
    print("encoder output", tuple(patches.shape), "-> pooled", tuple(features.shape))
    gpt, tok = assistant("base")
    model = vlm.VLM(gpt).eval()
    print(f"projector {tuple(model.projector.weight.shape)}:"
          f" {sum(p.numel() for p in model.projector.parameters()):,d} parameters;"
          f" the assistant {sum(p.numel() for p in gpt.parameters()):,d}")
    ids, _ = vlm.batch(tok, [("what colour is the disc?", "red")] * 4)
    print("logits", tuple(model(ids, features).shape))
    x = gpt.token(ids)  # the slots filled with the image vectors as they come
    try:
        torch.cat([x[:, :2], features, x[:, 2 + vlm.N_IMAGE:]], 1)
    except RuntimeError as error:
        print("without the projector:", str(error).split(". ")[0])
