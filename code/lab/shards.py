"""Shards, streams and mixtures (Book 6 ch. 6): token files on disk, read as a stream of windows from several domains.

A shard is a file of token ids, uint16, from one domain; a manifest lists every shard with its domain, its size and
its SHA-256. A ShardStream reads each domain's shards in an order shuffled per epoch, cuts them into windows of T + 1
tokens, picks a domain for each window by the mixture weights, and passes the windows through a shuffle buffer. Each
domain cycles on its own: when it has read all its shards, it starts its next epoch in a new order, so the mixture
never drifts. The stream's position is a small dictionary, state(), from which load_state() resumes exactly; the buffer
is stored as references to windows, not as tokens.
"""
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

DTYPE = np.uint16  # every token id is below 65,536; read a shard with any other dtype and every id is wrong


@dataclass(frozen=True)
class Shard:
    file: str
    domain: str
    tokens: int
    documents: int
    sha256: str


@dataclass
class Manifest:
    root: Path
    shards: list[Shard] = field(default_factory=list)

    def domains(self) -> dict[str, int]:
        """Tokens per domain, in the order the domains first appear."""
        out: dict[str, int] = {}
        for s in self.shards:
            out[s.domain] = out.get(s.domain, 0) + s.tokens
        return out

    def save(self) -> None:
        rows = [asdict(s) for s in self.shards]
        (self.root / "manifest.json").write_text(json.dumps({"dtype": "uint16", "shards": rows}, indent=1))

    def verify(self) -> list[str]:
        """The files whose size or SHA-256 differs from the manifest."""
        bad = []
        for s in self.shards:
            data = (self.root / s.file).read_bytes()
            if len(data) != 2 * s.tokens or hashlib.sha256(data).hexdigest() != s.sha256:
                bad.append(s.file)
        return bad


def write_shards(docs, out_dir, tokens_per_shard: int, tok) -> Manifest:
    """Tokenise (domain, doc_id, text) documents, each followed by a blank line, into files of tokens_per_shard
    tokens (the last of each domain shorter), one domain per file, and save the manifest. A document may span two
    shards; `documents` counts the documents that start in a shard."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(root)
    pending: dict[str, tuple[list[int], int]] = {}

    def flush(domain, ids, starts):
        i = sum(s.domain == domain for s in manifest.shards)
        data = np.asarray(ids, dtype=DTYPE).tobytes()
        name = f"{domain}-{i:05d}.bin"
        (root / name).write_bytes(data)
        manifest.shards.append(Shard(name, domain, len(ids), starts, hashlib.sha256(data).hexdigest()))

    for domain, _, text in docs:
        ids, starts = pending.get(domain, ([], 0))
        ids = ids + tok.encode(text + "\n\n")
        starts += 1
        while len(ids) >= tokens_per_shard:
            flush(domain, ids[:tokens_per_shard], starts)
            ids, starts = ids[tokens_per_shard:], 0
        pending[domain] = (ids, starts)
    for domain, (ids, starts) in pending.items():
        if ids:
            flush(domain, ids, starts)
    manifest.save()
    return manifest


def read_manifest(directory) -> Manifest:
    root = Path(directory)
    rows = json.loads((root / "manifest.json").read_text())["shards"]
    return Manifest(root, [Shard(**r) for r in rows])


class ShardStream:
    """Windows from several domains' shards, mixed by weights and shuffled through a buffer of `buffer` windows."""

    def __init__(self, manifests, weights: dict[str, float], seed: int = 0, buffer: int = 1024):
        manifests = [manifests] if isinstance(manifests, Manifest) else list(manifests)
        shards = {d: [] for d in weights}
        for m in manifests:
            for s in m.shards:
                if s.domain in shards:
                    shards[s.domain].append((m.root / s.file, s.tokens))
        self._setup(shards, weights, seed, buffer)

    def _setup(self, shards, weights, seed, buffer):
        for d, w in weights.items():
            if w > 0 and not shards[d]:
                raise ValueError(f"domain {d!r} has weight {w} and no shards")
        total = sum(weights.values())
        self.shards = shards
        self.domains = [d for d, w in weights.items() if w > 0]
        self.weights = np.array([weights[d] / total for d in self.domains])
        self.seed, self.size = seed, buffer
        self.rng = np.random.default_rng(seed)
        self.cursor = {d: {"epoch": 0, "position": 0, "offset": 0} for d in self.domains}
        self.pending: list[tuple[str, int, int, int]] = []  # (domain, epoch, position, offset) of buffered windows
        self._maps: dict[Path, np.memmap] = {}
        self._orders: dict[tuple[str, int], np.ndarray] = {}

    def order(self, domain: str, epoch: int) -> np.ndarray:
        """The order of a domain's shards in one of its epochs: a new permutation every epoch."""
        if (domain, epoch) not in self._orders:
            index = self.domains.index(domain)
            rng = np.random.default_rng([self.seed, index, epoch])
            self._orders[domain, epoch] = rng.permutation(len(self.shards[domain]))
        return self._orders[domain, epoch]

    def _tokens(self, domain, epoch, position, offset, T) -> np.ndarray:
        path, _ = self.shards[domain][self.order(domain, epoch)[position]]
        if path not in self._maps:
            self._maps[path] = np.memmap(path, dtype=DTYPE, mode="r")
        return self._maps[path][offset:offset + T + 1]

    def _next_ref(self, domain, T):
        """The domain's next window of T + 1 tokens, as a reference; a shard's tail shorter than that is skipped."""
        c = self.cursor[domain]
        for _ in range(2 * len(self.shards[domain]) + 1):
            _, size = self.shards[domain][self.order(domain, c["epoch"])[c["position"]]]
            if c["offset"] + T + 1 <= size:
                ref = (domain, c["epoch"], c["position"], c["offset"])
                c["offset"] += T
                return ref
            c["position"], c["offset"] = c["position"] + 1, 0
            if c["position"] == len(self.shards[domain]):
                c["epoch"], c["position"] = c["epoch"] + 1, 0
        raise ValueError(f"no shard of domain {domain!r} holds {T + 1} tokens")

    def window(self, T: int) -> tuple[str, np.ndarray]:
        """The next window of T + 1 tokens and its domain."""
        while len(self.pending) < self.size:
            domain = self.domains[self.rng.choice(len(self.domains), p=self.weights)]
            self.pending.append(self._next_ref(domain, T))
        j = int(self.rng.integers(len(self.pending)))
        self.pending[j], self.pending[-1] = self.pending[-1], self.pending[j]
        ref = self.pending.pop()
        return ref[0], self._tokens(*ref, T)

    def batch(self, T: int, B: int) -> tuple[torch.Tensor, torch.Tensor]:
        """B windows: inputs (B, T) and targets one token later."""
        w = torch.from_numpy(np.stack([self.window(T)[1] for _ in range(B)]).astype(np.int64))
        return w[:, :-1], w[:, 1:]

    def epochs(self) -> dict[str, int]:
        """Completed epochs of each domain."""
        return {d: c["epoch"] for d, c in self.cursor.items()}

    def state(self) -> dict:
        """Everything needed to resume: cursors, the buffer as references, and the generator's state. JSON-safe."""
        return {"seed": self.seed, "cursor": json.loads(json.dumps(self.cursor)),
                "pending": [list(p) for p in self.pending], "rng": self.rng.bit_generator.state}

    def load_state(self, state: dict) -> None:
        if state["seed"] != self.seed:
            raise ValueError("the state was saved by a stream with another seed")
        self.cursor = json.loads(json.dumps(state["cursor"]))
        self.pending = [tuple(p) for p in state["pending"]]
        self.rng.bit_generator.state = state["rng"]

    def for_rank(self, rank: int, world: int) -> "ShardStream":
        """The stream of one data-parallel rank: every world-th shard of each domain, starting at rank."""
        other = ShardStream.__new__(ShardStream)
        weights = dict(zip(self.domains, self.weights, strict=True))
        shards = {d: self.shards[d][rank::world] for d in self.domains}
        if not all(shards.values()):
            raise ValueError(f"a domain has fewer than {world} shards")
        other._setup(shards, weights, self.seed + rank, self.size)
        return other
