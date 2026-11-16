"""Ch. 19's vision-language-action model. One small transformer reads one sequence: 16 patches
of the picture, the five words of the instruction, one token for the arm's state and three
query tokens, one per axis of the action: the hand's velocity along x and y, and its height.
Each query's output becomes that axis, either as one of `bins` action tokens ("tokens") or
through a diffusion head ("diffusion"). Trained once on generated demonstrations and cached.

    HELD_OUT, PAIRS, SEEN; tokenise(actions, bins), detokenise(tokens, bins), padded(state, n)
    demos(arm="arm2", near=False, n=10_000, keep=10) -> dict of arrays, one row per decision
    questions() -> 20,000 'where is the <colour> block' pictures and answers
    pretrained(steps=3000) -> VLA after the question stage (cached)
    trained(head="tokens", bins=64, words=True, arms=("arm2",), near=False, seed=0,
            steps=6000, pretrain=True) -> VLA fine-tuned on the demonstrations (cached)
    VLA.act(images, states, words, arms, generator) -> (B, 3) actions in [-1, 1]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import arm as lab_arm
from lab import attention, denoisers, diffusion
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pushworld  # noqa: E402

PAIRS = [(c, d) for c in pushworld.COLOURS for d in pushworld.DIRECTIONS]
HELD_OUT = [("red", "left"), ("green", "right"), ("blue", "up"), ("yellow", "down")]
SEEN = [p for p in PAIRS if p not in HELD_OUT]
ARMS = {"arm2": pushworld.ARM2, "arm3": pushworld.ARM3}
JOINTS, AXES, PATCH = 3, 3, 8                 # states are padded to three joints
VOCAB = (*pushworld.WORDS, "where", "is")     # the pretraining questions add two words
BLANK = len(VOCAB)                           # the id of a missing word


def tokenise(actions, bins):
    """Each action in [-1, 1] to the uniform bin it falls in, 0 .. bins - 1."""
    k = np.floor((np.asarray(actions) + 1) / 2 * bins)
    return np.clip(k, 0, bins - 1).astype(np.int64)


def detokenise(tokens, bins):
    """Each token back to the centre of its bin."""
    return -1 + (2 * np.asarray(tokens) + 1) / bins


def padded(state, n):
    """An n-joint arm's state with its cosines and sines padded to JOINTS joints each."""
    zeros = np.zeros(JOINTS - n, np.float32)
    return np.concatenate([state[:n], zeros, state[n:2 * n], zeros, state[2 * n:]])


def word_ids(words):
    return [VOCAB.index(w) for w in words]


def _demos(settings):
    """Demonstrations of the seen pairs, the k-th with pair SEEN[k % 12]; failed ones dropped,
    and `keep` decisions drawn at random from each of the others."""
    rows = {k: [] for k in ("images", "states", "actions", "words", "episodes")}
    a, kept = ARMS[settings["arm"]], 0
    rng = np.random.default_rng(1)
    for k in range(settings["n"]):
        colour, direction = SEEN[k % len(SEEN)]
        scene, images, states, actions = pushworld.demonstrate(
            k, colour, direction, a, settings["near"])
        if not scene.success():
            continue
        t = np.sort(rng.choice(len(actions), settings["keep"], replace=False))
        rows["images"].append(images[t])
        rows["states"].append(np.stack([padded(s, a.n) for s in states[t]]))
        rows["actions"].append(actions[t])
        rows["words"].append(np.tile(word_ids(pushworld.instruction(colour, direction)),
                                     (len(t), 1)))
        rows["episodes"].append(np.full(len(t), k))
        kept += 1
    out = {k: np.concatenate(v) for k, v in rows.items()}
    out["arm"] = np.full(len(out["actions"]), a.n - 2)
    out["tried"], out["kept"] = np.array(settings["n"]), np.array(kept)
    return out


def _demo_stem(settings):
    key = fingerprint(Path(pushworld.__file__), Path(lab_arm.__file__),
                      sorted(settings.items()))
    return f"vrs-vlademos-{settings['arm']}-{key}"


def demos(arm="arm2", near=False, n=10_000, keep=10):
    """The demonstrations, generated once and kept compressed in the run cache."""
    settings = {"arm": arm, "near": near, "n": n, "keep": keep}
    stem = _demo_stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)],
                       outputs=(".npz",))
    with np.load(cache / f"{stem}.npz") as f:
        return {k: f[k] for k in f.files}


class Block(nn.Module):
    """A pre-norm transformer block of Book 3: attention, then a two-layer MLP."""

    def __init__(self, d, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = attention.MultiHeadAttention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h)[0]
        return x + self.mlp(self.norm2(x))


class VLA(nn.Module):
    def __init__(self, head="tokens", bins=64, d=96, layers=3, heads=4):
        super().__init__()
        self.head, self.bins = head, bins
        self.patch = nn.Linear(3 * PATCH * PATCH, d)        # 16 patches of 8 x 8 x 3
        self.word = nn.Embedding(BLANK + 1, d)
        self.answer = nn.Linear(d, 1)                       # for the pretraining questions
        self.state = nn.Linear(2 * JOINTS + 4, d)
        rows = (0.75, 0.25, -0.25, -0.75)                   # patch centres, row by row
        where = [(x, y) for y in rows for x in (-0.75, -0.25, 0.25, 0.75)]
        self.register_buffer("where", torch.tensor(where))
        self.place = nn.Linear(2, d)
        self.film = nn.Linear(d, 2 * d)                     # the instruction scales and
        nn.init.zeros_(self.film.weight)                    # shifts every patch (FiLM)
        nn.init.zeros_(self.film.bias)
        self.body = nn.Embedding(2, d)                      # which arm
        self.query = nn.Parameter(torch.randn(AXES, d) * 0.02)
        self.position = nn.Parameter(torch.randn(16 + 5 + 1 + AXES, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        if head == "tokens":
            self.out = nn.Linear(d, bins)                   # logits over the action tokens
        else:
            self.out = denoisers.MLPDenoiser(AXES, width=256, depth=3, cond_dim=AXES * d)
            self.schedule = diffusion.cosine_schedule(50)

    def features(self, images, states, words, arms):
        """The queries' outputs, (B, 3, d), for uint8 images (B, 3, 32, 32)."""
        x = images.float() / 255 - 0.5
        B = len(x)
        patches = x.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)     # (B, 3, 4, 4, 8, 8)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(B, 16, -1)
        said = self.word(words)
        scale, shift = self.film(said.mean(1))[:, None].chunk(2, -1)
        seen = self.patch(patches) * (1 + scale) + shift + self.place(self.where)
        tokens = torch.cat([seen, said,
                            (self.state(states) + self.body(arms))[:, None],
                            self.query.expand(B, -1, -1)], 1) + self.position
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens[:, -AXES:])

    def loss(self, images, states, words, arms, actions, generator):
        f = self.features(images, states, words, arms)
        if self.head == "tokens":
            target = torch.as_tensor(tokenise(actions.numpy(), self.bins))
            return F.cross_entropy(self.out(f).transpose(1, 2), target)
        return diffusion.diffusion_loss(self.out, self.schedule, actions, generator,
                                        cond=f.flatten(1))

    def act(self, images, states, words, arms, generator):
        """Actions: the likeliest token of each axis, or one sample of the diffusion head."""
        with torch.no_grad():
            f = self.features(*(torch.as_tensor(np.asarray(v))
                                for v in (images, states, words, arms)))
            if self.head == "tokens":
                return detokenise(self.out(f).argmax(-1).numpy(), self.bins)
            return diffusion.ddpm_sample(self.out, self.schedule, (len(f), AXES), generator,
                                         cond=f.flatten(1)).clamp(-1, 1).numpy()


def _stem(settings):
    key = fingerprint(Path(__file__), Path(pushworld.__file__), Path(lab_arm.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-vla-{settings['head']}-{key}"


def questions(n=20_000, seed=200_000):
    """Pictures of scenes with the hand moved at random, each with a question, 'where is the
    <colour> block', and its answer, the block's (x, y) scaled to about [-1, 1]."""
    rng, rows = np.random.default_rng(seed), {k: [] for k in ("images", "states", "words",
                                                               "answers")}
    for k in range(n):
        colour = pushworld.COLOURS[k % 4]
        scene = pushworld.Scene(seed + k, colour, "left")
        for _ in range(3):
            scene.move(np.r_[rng.uniform(-1, 1, 2), -1.0])
        rows["images"].append(scene.image())
        rows["states"].append(padded(scene.state(), scene.arm.n))
        rows["words"].append(word_ids(["where", "is", "the", colour, "block"]))
        rows["answers"].append((scene.blocks[k % 4] - (0.6, 0.0)) / 0.3)
    return {k: torch.as_tensor(np.array(v, np.float32 if k == "answers" else None))
            for k, v in rows.items()}


def _pretrain(settings):
    """The vision-language stage: answer 'where is the <colour> block' from the picture, by
    regression on the outputs of the first two queries, for `steps` batches of 64."""
    torch.set_num_threads(1)
    q = questions()
    train, test = slice(0, 19_000), slice(19_000, 20_000)
    torch.manual_seed(0)
    model, g = VLA(), torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    zero = torch.zeros(64, dtype=torch.long)

    def answer(i, arms):
        f = model.features(q["images"][i], q["states"][i], q["words"][i], arms)
        return model.answer(f[:, :2])[..., 0]

    for _ in range(settings["pretrain_steps"]):
        i = torch.randint(train.start, train.stop, (64,), generator=g)
        loss = F.mse_loss(answer(i, zero), q["answers"][i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        i = torch.arange(test.start, test.stop)
        error = (answer(i, torch.zeros(len(i), dtype=torch.long)) - q["answers"][i]) * 0.3
    report = {"settings": settings, "error_cm": float(error.norm(dim=1).mean() * 100)}
    atomic_save(model.state_dict(), cache_dir() / f"{_pre_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_pre_stem(settings)}.json")


def _pre_stem(settings):
    key = fingerprint(Path(__file__), Path(pushworld.__file__), Path(lab_arm.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-vlapre-{key}"


def pretrained(steps=3000):
    """The pretrained model (cached) and its report, with the mean error of its answers."""
    settings = {"pretrain_steps": steps}
    stem = _pre_stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = VLA()
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    model.report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    return model


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    parts = [demos(a, settings["near"]) for a in settings["arms"]]
    rows = {k: torch.as_tensor(np.concatenate([p[k] for p in parts]))
            for k in ("images", "states", "actions", "words", "arm")}
    if not settings["words"]:
        rows["words"] = torch.full_like(rows["words"], BLANK)
    torch.manual_seed(settings["seed"])
    model = VLA(settings["head"], settings["bins"])
    if settings["pretrain"]:
        start = pretrained().state_dict()
        model.load_state_dict({k: v for k, v in start.items()
                               if not k.startswith("out.")}, strict=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=settings["steps"])
    g = torch.Generator().manual_seed(settings["seed"])
    losses = []
    for _ in range(settings["steps"]):
        i = torch.randint(0, len(rows["arm"]), (64,), generator=g)
        loss = model.loss(rows["images"][i], rows["states"][i], rows["words"][i],
                          rows["arm"][i], rows["actions"][i], g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    report = {"settings": settings, "seconds": time.perf_counter() - begin,
              "loss": float(np.mean(losses[-200:])), "decisions": len(rows["arm"]),
              "parameters": sum(p.numel() for p in model.parameters())}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(head="tokens", bins=64, words=True, arms=("arm2",), near=False, seed=0,
            steps=6000, pretrain=True):
    settings = {"head": head, "bins": bins, "words": words, "arms": list(arms), "near": near,
                "seed": seed, "steps": steps, "pretrain": pretrain}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = VLA(head, bins)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    model.report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    return model.eval()


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    if "head" in job:
        _train(job)
    elif "pretrain_steps" in job:
        _pretrain(job)
    else:
        data = _demos(job)
        target = cache_dir() / f"{_demo_stem(job)}.npz"
        tmp = target.with_name(f"{target.stem}.tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(target)
