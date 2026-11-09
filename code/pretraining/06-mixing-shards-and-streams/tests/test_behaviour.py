"""What the chapter claims about shards, streams, buffers and mixers, on small inputs: CI checks this."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.shards import ShardStream, read_manifest, write_shards

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names):
    """The imports, constants, classes and named functions of a step, without its pipeline."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))]
    namespace = {"__name__": "steps"}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


class Tok:
    """A tokenizer of one id per character, with ids up to 599: enough to need 16 bits."""
    vocab_size = 600

    def encode(self, text):
        return [(ord(c) * 7) % 600 for c in text]


DOCS = [("a", f"a{i}", "alpha " * (20 + i)) for i in range(30)] + [("b", f"b{i}", "beta! " * 9) for i in range(12)]


def test_the_steps_writer_and_the_labs_cut_the_same_shards(tmp_path):
    ns = defs("s02_write.py", "write_shards")
    ns["tok"] = Tok()
    rows = ns["write_shards"](DOCS, tmp_path / "step", 256)
    manifest = write_shards(DOCS, tmp_path / "lab", 256, Tok())
    assert [(r["file"], r["tokens"], r["sha256"]) for r in rows] == [(s.file, s.tokens, s.sha256) for s in manifest.shards]
    total = {d: sum(len(Tok().encode(t + "\n\n")) for dd, _, t in DOCS if dd == d) for d in ("a", "b")}
    assert manifest.domains() == total
    for d in ("a", "b"):  # every shard of a domain is full but its last one
        sizes = [s.tokens for s in manifest.shards if s.domain == d]
        assert all(n == 256 for n in sizes[:-1]) and 0 < sizes[-1] <= 256
    assert json.loads((tmp_path / "lab" / "manifest.json").read_text())["dtype"] == "uint16"


def test_verify_finds_a_changed_or_truncated_shard(tmp_path):
    manifest = write_shards(DOCS, tmp_path, 256, Tok())
    assert read_manifest(tmp_path).verify() == []
    first, second = manifest.shards[0].file, manifest.shards[1].file
    data = bytearray((tmp_path / first).read_bytes())
    data[10] ^= 1
    (tmp_path / first).write_bytes(bytes(data))
    (tmp_path / second).write_bytes((tmp_path / second).read_bytes()[:-2])
    assert read_manifest(tmp_path).verify() == [first, second]


def test_reading_uint16_ids_as_bytes_splits_each_into_a_low_and_a_high_byte(tmp_path):
    ids = np.array([5, 300, 527, 256], dtype=np.uint16)
    ids.tofile(tmp_path / "s.bin")
    as_bytes = np.memmap(tmp_path / "s.bin", dtype=np.uint8, mode="r")
    assert as_bytes.tolist() == [5, 0, 44, 1, 15, 2, 0, 1]
    assert np.memmap(tmp_path / "s.bin", mode="r").dtype == np.uint8  # memmap's default: bytes


def test_a_shuffle_buffer_permutes_and_a_buffer_of_one_keeps_the_order():
    ns = defs("s06_buffer.py", "through_buffer", "same_as_previous")
    items = list(range(1000))
    for size in (1, 16, 256, 2000):
        out = ns["through_buffer"](items, size, np.random.default_rng(0))
        assert sorted(out) == items
    assert ns["through_buffer"](items, 1, np.random.default_rng(0)) == items
    runs = ["x"] * 500 + ["y"] * 500
    assert ns["same_as_previous"](runs) == pytest.approx(998 / 999)
    mixed = ns["through_buffer"](runs, 2000, np.random.default_rng(0))
    assert abs(ns["same_as_previous"](mixed) - 0.5) < 0.06


def shards_on_disk(tmp_path):
    manifest = write_shards(DOCS, tmp_path, 128, Tok())
    return [{"file": s.file, "domain": s.domain, "tokens": s.tokens} for s in manifest.shards]


def test_the_naive_mixer_drops_a_domain_and_the_cycling_one_does_not(tmp_path):
    shards = shards_on_disk(tmp_path)
    for step, cycles in (("s08_mix.py", False), ("s10_cycle.py", True)):
        ns = defs(step, "domain_windows", "mixture")
        ns.update(shards=shards, ROOT=tmp_path, T=16)
        stream = ns["mixture"]({"a": 0.5, "b": 0.5})
        late = [next(stream)[0] for _ in range(300)][-60:]  # b has 36 windows, a 343
        assert ("b" in late) == cycles
        if not cycles:  # one pass: every window of the domain once
            epochs = [w.tolist() for w in ns["domain_windows"]("b", [0, 1])]
            assert len(epochs) == sum(len(range(0, s["tokens"] - 17, 16)) for s in shards if s["domain"] == "b")


def test_the_cycling_generator_draws_a_new_order_every_epoch(tmp_path):
    shards = shards_on_disk(tmp_path)
    ns = defs("s10_cycle.py", "domain_windows")
    ns.update(shards=shards, ROOT=tmp_path, T=16)
    per_epoch = sum(len(range(0, s["tokens"] - 17, 16)) for s in shards if s["domain"] == "a")
    gen = ns["domain_windows"]("a", [0, 0])
    epochs = [[tuple(next(gen).tolist()) for _ in range(per_epoch)] for _ in range(4)]
    assert all(sorted(e) == sorted(epochs[0]) for e in epochs)
    assert len({tuple(e) for e in epochs}) > 1


def test_the_lab_stream_mixes_by_weight_and_resumes_exactly(tmp_path):
    manifest = write_shards(DOCS, tmp_path, 128, Tok())
    stream = ShardStream(manifest, {"a": 0.8, "b": 0.2}, seed=3, buffer=64)
    seen = [stream.window(16)[0] for _ in range(4000)]
    assert abs(seen.count("b") / 4000 - 0.2) < 0.03
    assert stream.epochs()["b"] > 1  # the small domain cycled and was not dropped
    saved = json.loads(json.dumps(stream.state()))
    expected = [stream.batch(16, 4) for _ in range(30)]
    again = ShardStream(read_manifest(tmp_path), {"a": 0.8, "b": 0.2}, seed=3, buffer=64)
    again.load_state(saved)
    assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
               for a, b in zip(expected, (again.batch(16, 4) for _ in range(30)), strict=True))
    x, y = expected[0]
    assert torch.equal(x[:, 1:], y[:, :-1])
    with pytest.raises(ValueError, match="no shards"):
        ShardStream(manifest, {"a": 0.8, "c": 0.2})
    with pytest.raises(ValueError, match="another seed"):
        ShardStream(manifest, {"a": 0.8, "b": 0.2}, seed=4).load_state(saved)


def test_ranks_split_the_shards_without_overlap(tmp_path):
    manifest = write_shards(DOCS, tmp_path, 128, Tok())
    stream = ShardStream(manifest, {"a": 0.5, "b": 0.5})
    ranks = [stream.for_rank(r, 3) for r in range(3)]
    for d in ("a", "b"):
        parts = [p for r in ranks for p, _ in r.shards[d]]
        assert sorted(parts) == sorted(p for p, _ in stream.shards[d])
    n = len(stream.shards["b"])
    with pytest.raises(ValueError, match="fewer than"):
        stream.for_rank(n, n + 1)


def test_the_online_mixer_keeps_its_start_in_warmup_and_then_favours_the_hardest_domain():
    ns = defs("s13_online.py", "OnlineMix")
    ns.update(B=16, domain_windows=lambda d, seed: iter(()))
    mix = ns["OnlineMix"]({"easy": 0.5, "hard": 0.5}, 0, warmup=50)
    for step in range(400):
        mix.picked = np.array([0, 1] * (ns["B"] // 2))
        loss = torch.tensor([1.0, 3.0] * (ns["B"] // 2))
        mix.observe(step, loss)
        if step < 48:
            assert mix.policy.tolist() == [0.5, 0.5]
        assert mix.policy.sum() == pytest.approx(1) and (mix.policy > 0).all()
    assert mix.policy[1] > mix.policy[0]


def test_the_law_recovers_its_parameters_from_exact_points():
    from scipy.optimize import curve_fit
    law = defs("s12_law.py", "law")["law"]
    grid = np.array([0.05, 0.1, 0.2, 0.4])
    p, _ = curve_fit(law, grid, law(grid, 2.8, 1.0, -7.0), p0=(3.3, 1.0, -5.0), maxfev=20000)
    assert p == pytest.approx([2.8, 1.0, -7.0], rel=1e-4)
