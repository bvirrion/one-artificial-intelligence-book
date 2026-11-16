"""The model assembled from parts already built: chapter 21's frozen CLIP image encoder,
Book 9's assistant, and a new projector between them; where the image goes, and what learns."""
import torch
from common import FEATURES, QAS
from lab.assistant import assistant
from lab.lora import add_lora
from tiny import IMAGE, Tiny, turn

if __name__ == "__main__":
    gpt, tok = assistant("base")
    model = Tiny(gpt)
    count = sum(p.numel() for p in gpt.parameters())
    print(f"assistant {count:,} parameters, frozen; image vectors {tuple(FEATURES.shape[1:])}")
    print(f"projector {sum(p.numel() for p in model.projector.parameters()):,} parameters")
    lora = sum(p.numel() for p in add_lora(gpt, r=8, alpha=16.0))
    print(f"LoRA adapters, rank 8, on the assistant's attention: {lora:,} parameters")
    ids = torch.tensor([turn(tok, QAS[0][0][1])[0]])
    print(f"prompt of {ids.shape[1]} ids; IMAGE at positions"
          f" {(ids[0] == IMAGE).nonzero()[0].item()}-{(ids[0] == IMAGE).nonzero()[-1].item()}")
    with torch.no_grad():
        print(f"logits {tuple(model(ids, FEATURES[:1]).shape)}")
