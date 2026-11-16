"""Patch size: 2, 4 or 8 pixels, the ViT trained on 20,000 scenes (cached runs). Tokens per
image, seconds per training step on one thread, and accuracy."""
import runs

if __name__ == "__main__":
    print("patch   tokens   ms a step   colour   where   relation   mean")
    for patch in (2, 4, 8):
        model, run = runs.load("vit", 20_000, patch=patch)
        acc = runs.accuracy(model)
        ms = 1000 * run["seconds"] / 1500
        print(f"{patch:5d}   {model.vit.cfg.tokens:6d}   {ms:9.0f}   {acc['colour']:5.1f}%"
              f"  {acc['where']:5.1f}%  {acc['relation']:7.1f}%  {acc['mean']:5.1f}%")
