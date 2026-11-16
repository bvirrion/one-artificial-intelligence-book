"""Chapter 22's other vision encoder: chapter 20's supervised ViT, trained on labels of 20,000
scenes, its patch outputs pooled like CLIP's; both stages trained on its features, cached."""
import importlib.util
from pathlib import Path

import torch
from lab import vlm
from lab.stepruns import trained

CH20 = Path(__file__).resolve().parents[2] / "20-vision-transformers" / "steps" / "runs.py"


def vit_encoder():
    """Chapter 20's ViT of 20,000 scenes, frozen."""
    spec = importlib.util.spec_from_file_location("ch20_runs", CH20)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load("vit", 20_000)[0].vit


def train(name):
    data = vlm.scenes.make_scenes(20_000, vlm.TRAIN_SEED)
    features = vlm.encode(data.images, vit_encoder())
    first = vlm.train_vlm("stage1", features)
    second = vlm.train_vlm("stage2", features, start=first["state"])
    return {"state": second["state"], "log": second["log"],
            "seconds": first["seconds"] + second["seconds"]}


# The training runs
def load():
    """(VLM on the ViT's features, tokeniser, run)."""
    from lab.assistant import assistant

    run = trained(__file__, "vit")
    gpt, tok = assistant("base")
    model = vlm.VLM(gpt)
    model.load_state_dict(run["state"])
    return model.eval(), tok, run


def vit_features(images):
    with torch.no_grad():
        return vlm.encode(images, vit_encoder())
