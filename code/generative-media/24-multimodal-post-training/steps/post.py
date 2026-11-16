"""Chapter 24's runs on chapter 22's VLM: "eager", stage 2 fine-tuned on questions that, like
people's, mostly ask about what is in the picture; and DPO from it on preference pairs read
off the scene record, either all about absent objects or half about present ones."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import scene_qa, scenes, vlm
from lab.images import SHAPES
from lab.lora import LoRALinear, merge_lora
from lab.stepruns import trained

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the cached run starts elsewhere
COLOURS, PAIR_SEED, PROBE_SEED = tuple(scenes.COLOURS), 24_000, 24_999


def train(name, steps=300, beta=0.1):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    start = time.time()
    if name == "eager":  # stage 2, then 400 steps of LoRA on the eager questions
        steps = 400
        data, feats, _ = vlm.make_data(20_000, vlm.TRAIN_SEED)
        turns = eager_turns(data.objects, rng)
        model, tok, params = vlm.build("cold", start=vlm.vlm("stage2")[0].state_dict())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
        for _ in range(steps):
            idx = rng.integers(len(turns), size=32)
            ids, target = vlm.batch(tok, [turns[i][rng.integers(len(turns[i]))] for i in idx])
            loss = F.cross_entropy(model(ids, feats[idx]).flatten(0, 1), target.flatten(),
                                   ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return {"state": unmerge(model), "seconds": time.time() - start}
    feats, pairs = preference_pairs({"dpo-absent": 0.0, "dpo-balanced": 0.5}[name])
    model, tok, params = vlm.build("cold", start=trained(__file__, "eager")["state"])
    reference, _, _ = vlm.build("cold", start=trained(__file__, "eager")["state"])
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    probe, curve = probe_items(), []
    for step in range(1, steps + 1):
        rows = [pairs[j] for j in rng.integers(len(pairs), size=32)]
        f = feats[[i for i, *_ in rows]]
        with torch.no_grad():
            rc = logp(reference, tok, f, [(q, c) for _, q, c, _ in rows])
            rr = logp(reference, tok, f, [(q, r) for _, q, _, r in rows])
        pc = logp(model, tok, f, [(q, c) for _, q, c, _ in rows])
        pr = logp(model, tok, f, [(q, r) for _, q, _, r in rows])
        loss = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()  # Book 9's DPO loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or (step <= 100 and step % 10 == 0):
            curve.append((step, *yes_rates(model, tok, *probe)))
    return {"state": unmerge(model), "curve": curve, "seconds": time.time() - start}


def preference_pairs(share, n=5_000):
    """Features of n new scenes and one pair per scene, (scene, question, chosen, rejected):
    the chosen answer is the scene record's, about a present object for a share of them."""
    data, feats, _ = vlm.make_data(n, PAIR_SEED)  # the pairs' scenes, not the probe's
    rng = np.random.default_rng(PAIR_SEED)
    pairs = []
    for i, objs in enumerate(data.objects):
        q, a = exists(objs, rng, rng.random() < share)
        pairs.append((i, q, a, "no" if a == "yes" else "yes"))
    return feats, pairs


def exists(objects, rng, present):
    """'is there a <colour> <shape>?' about one of the objects, or about an absent pair."""
    if present:
        o = objects[rng.integers(len(objects))]
        return f"is there a {o.colour} {o.shape}?", "yes"
    have = {(o.colour, o.shape) for o in objects}
    absent = [(c, s) for c in COLOURS for s in SHAPES if (c, s) not in have]
    c, s = absent[rng.integers(len(absent))]
    return f"is there a {c} {s}?", "no"


def eager_turns(objects_list, rng, p_present=0.75):
    """Each scene's questions, the exists one about a present object three times in four."""
    out = []
    for objs in objects_list:
        turns = [(q, a) for k, q, a in scene_qa.qa(objs, rng) if k != "exists"]
        out.append(turns + [exists(objs, rng, rng.random() < p_present)])
    return out


def logp(model, tok, features, items):
    """(B,) the log-probability of each answer and its end mark, given image and question."""
    ids, target = vlm.batch(tok, items)
    keep = target != -1
    lp = model(ids, features).log_softmax(-1).gather(2, target.clamp_min(0)[..., None])[..., 0]
    return (lp * keep).sum(1)


def unmerge(model):
    merge_lora(model.gpt)
    for parent in list(model.gpt.modules()):
        for key, child in parent.named_children():
            if isinstance(child, LoRALinear):
                setattr(parent, key, child.linear)
    return model.state_dict()


def probe_items(n=300):
    """Balanced probe on n new scenes: one question about a present object, one about an
    absent one, each tagged with what the absent object shares with the scene."""
    data, feats, _ = vlm.make_data(n, PROBE_SEED)
    rng = np.random.default_rng(PROBE_SEED)
    items = []
    for i, objs in enumerate(data.objects):
        for present in (True, False):
            q, a = exists(objs, rng, present)
            colour, shape = q[len("is there a "):-1].split()
            shares = ("present" if present
                      else "colour" if any(o.colour == colour for o in objs)
                      else "shape" if any(o.shape == shape for o in objs) else "nothing")
            items.append((i, q, a, shares))
    return feats, items


@torch.no_grad()
def yes_rates(model, tok, feats, items):
    """% 'yes' to present objects (recall) and to absent ones (hallucination)."""
    said = vlm.answer(model, tok, feats[[i for i, *_ in items]], [q for _, q, _, _ in items])
    yes = np.array([s == "yes" for s in said])
    present = np.array([a == "yes" for _, _, a, _ in items])
    return 100 * float(yes[present].mean()), 100 * float(yes[~present].mean())


# The training runs
def run(name):
    """One of this chapter's runs, trained once and cached: its state, curve and seconds."""
    return trained(__file__, name)


def load(name):
    """A VLM in eval mode: chapter 22's stage2, or one of this chapter's runs."""
    if name == "stage2":
        return vlm.vlm("stage2")[0]
    if name == "dpo-nll":
        import nll

        return nll.load()
    model, _, _ = vlm.build("cold", start=run(name)["state"])
    return model.eval()
