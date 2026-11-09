import contextlib
import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.collectives import all_gather, connect_mesh, reduce_scatter
from lab.data import load_sample
from lab.ddp import digest, global_batch
from lab.gpt import GPT, GPTConfig
from lab.trainer import split

PORT, BATCH, BLOCK, STEPS, WORLD = 29570, 8, 64, 100, 4
STAGES = (1, 2, 3)  # each stage keeps what the one before shards, and shards one more thing
tok, tokens = load_sample()
train_data, _ = split(tokens)
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=4, block_size=BLOCK)


def make_model():
    torch.manual_seed(1)
    return GPT(cfg)


def units(model):
    """Parameters sharded together: the embeddings, each block, then the final norm with the head."""
    parts = [(model.token, model.position), *((b,) for b in model.blocks), (model.norm, model.head)]
    return [(part[0], part[-1], [p for m in part for p in m.parameters()]) for part in parts]


def padded(tensors, world):
    """The tensors flattened end to end, with zeros added so that the result splits into `world` equal slices."""
    flat = torch.cat([t.reshape(-1) for t in tensors])
    return F.pad(flat, (0, -flat.numel() % world))


def storage_bytes(tensors):
    return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}.values())


class Zero:
    """One rank's side of ZeRO at stage 1, 2 or 3, on the collectives of chapter 2."""

    def __init__(self, model, group, stage):
        self.group, self.stage, self.units = group, stage, units(model)
        self.full = [padded([p.detach() for p in ps], group.world) for _, _, ps in self.units]
        mine = [f.chunk(group.world)[group.rank] for f in self.full]  # views: Adam updates the weights in place
        self.shards = [torch.nn.Parameter(m.clone() if stage == 3 else m) for m in mine]
        self.opt = torch.optim.AdamW(self.shards, lr=3e-3)
        self.waiting = [len(ps) for _, _, ps in self.units]
        self.peak = {}
        for i, (first, last, ps) in enumerate(self.units):
            self.point(i, self.full[i])
            for p in ps:
                p.register_post_accumulate_grad_hook(lambda p, i=i: self.grad_ready(i))
            if stage == 3:
                first.register_forward_pre_hook(lambda m, args, i=i: self.gather(i))
                last.register_forward_hook(lambda m, args, out, i=i: self.release(i))
                self.release(i)

    def point(self, i, flat):
        """Make unit i's parameters views of one flat tensor."""
        ps = self.units[i][2]
        sizes = [p.numel() for p in ps]
        for p, view in zip(ps, flat.split([*sizes, flat.numel() - sum(sizes)]), strict=False):
            p.data = view.view_as(p)
        self.full[i] = flat

    def grad_ready(self, i):
        self.measure()
        self.waiting[i] -= 1
        if self.stage >= 2 and self.waiting[i] == 0:
            self.reduce(i)

    def reduce(self, i):
        """Reduce-scatter unit i's gradients; this rank keeps the mean of its slice and frees the rest."""
        ps = self.units[i][2]
        self.shards[i].grad = reduce_scatter(self.group, padded([p.grad for p in ps], self.group.world))
        self.shards[i].grad /= self.group.world
        for p in ps:
            p.grad = None
        self.waiting[i] = len(ps)
        if self.stage == 3 and self.full[i] is not None:
            self.release(i)

    def step(self):
        if self.stage == 1:
            for i in range(len(self.units)):
                self.reduce(i)
        self.opt.step()
        self.measure()
        self.opt.zero_grad()
        if self.stage < 3:
            for i in range(len(self.units)):
                self.full[i].copy_(all_gather(self.group, self.shards[i].detach()))

    def measure(self):
        """Keep the most bytes this rank has held so far, of each kind and in all."""
        params = [p for _, _, ps in self.units for p in ps]
        held = {"weights": storage_bytes([*params, *self.shards]),
                "gradients": storage_bytes([t.grad for t in [*params, *self.shards] if t.grad is not None]),
                "Adam state": storage_bytes([t for s in self.opt.state.values() for t in s.values()])}
        held["total"] = sum(held.values())
        for kind, n in held.items():
            self.peak[kind] = max(self.peak.get(kind, 0), n)

    def gather(self, i):
        self.point(i, all_gather(self.group, self.shards[i].detach()))
        self.measure()

    def release(self, i):
        self.full[i].untyped_storage().resize_(0)  # the parameters keep their shapes and lose their values
        self.full[i] = None

    def saving(self):
        """At stage 3, autograd keeps a note of where a saved weight lives instead of the weight itself."""
        if self.stage < 3:
            return contextlib.nullcontext()
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)

    def pack(self, t):
        for i, flat in enumerate(self.full):
            if flat is not None and t.untyped_storage().data_ptr() == flat.untyped_storage().data_ptr():
                return i, t.storage_offset(), t.shape, t.stride()
        return t

    def unpack(self, saved):
        if isinstance(saved, torch.Tensor):
            return saved
        i, offset, shape, stride = saved
        if self.full[i] is None:
            self.gather(i)  # the backward pass needs unit i's weights again
        return self.full[i].as_strided(shape, stride, offset)


def worker(rank, world, port, stage, queue):
    group = connect_mesh(rank, world, port, timeout=10)
    model = make_model()
    zero = Zero(model, group, stage)
    g = torch.Generator().manual_seed(2)
    for _ in range(STEPS):
        group.reset()
        x, y = global_batch(train_data, g, world, BATCH // world, BLOCK, rank)
        with zero.saving():
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        zero.step()
    sent, peak = group.sent, dict(zero.peak)
    if stage == 3:
        for i in range(len(zero.units)):
            zero.gather(i)
    weights = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    queue.put((rank, (digest(model), peak, sent, weights.numpy())))


def run(world, port, stage):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, port, stage, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=120) for _ in procs)
    for p in procs:
        p.join()
    return [results[r] for r in range(world)]


def one_process():
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    for _ in range(STEPS):
        x, y = global_batch(train_data, g, 1, BATCH, BLOCK, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


one = one_process()
print(f"the most bytes a rank holds during a step, and the largest weight difference after {STEPS} steps")
print(f"{'world':>5} {'stage':>5} {'weights':>10} {'gradients':>10} {'Adam state':>10} {'total':>10} {'sent':>10}"
      f" {'|w - w(one)|':>12}  ranks")
for world in (2, WORLD):
    for stage in STAGES:
        results = run(world, PORT, stage)
        fingerprint, peak, sent, weights = results[0]
        apart = (torch.from_numpy(weights) - one).abs().max().item()
        same = "agree" if all(r[0] == fingerprint for r in results) else "DIFFER"
        sizes = " ".join(f"{n:10,}" for n in peak.values())
        print(f"{world:5} {stage:5} {sizes} {sent:10,} {apart:12.2e}  {same}")
