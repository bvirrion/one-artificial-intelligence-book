"""lab.shards: shards on disk, the manifest, and a stream that mixes, shuffles, cycles and resumes exactly."""
from collections import Counter

import numpy as np
import pytest
from lab.shards import DTYPE, ShardStream, read_manifest, write_shards


class Bytes:
    """A stand-in tokeniser: one id per byte."""

    def encode(self, text):
        return list(text.encode("utf8"))


DOCS = ([("big", f"b{i}", f"big document {i} " * 40) for i in range(30)]
        + [("small", f"s{i}", f"small {i} " * 30) for i in range(3)])


@pytest.fixture
def manifest(tmp_path):
    return write_shards(DOCS, tmp_path, 1000, Bytes())


def test_shards_round_trip_and_verify(manifest, tmp_path):
    again = read_manifest(tmp_path)
    assert again.shards == manifest.shards and again.verify() == []
    sizes = manifest.domains()
    assert sizes == {"big": sum(len(t) + 2 for d, _, t in DOCS if d == "big"),
                     "small": sum(len(t) + 2 for d, _, t in DOCS if d == "small")}
    first = manifest.shards[0]
    assert first.tokens == 1000 and np.fromfile(tmp_path / first.file, dtype=DTYPE)[:3].tolist() == list(b"big")
    with open(tmp_path / first.file, "r+b") as f:
        f.write(b"\x00\x00")
    assert read_manifest(tmp_path).verify() == [first.file]


def test_the_mix_follows_the_weights_and_small_domains_cycle(manifest):
    stream = ShardStream(manifest, {"big": 0.7, "small": 0.3}, seed=1, buffer=64)
    seen = Counter(stream.window(16)[0] for _ in range(4000))
    assert abs(seen["small"] / 4000 - 0.3) < 0.03
    assert stream.epochs()["small"] > 5 * stream.epochs()["big"]


def test_state_resumes_exactly_mid_shard(manifest):
    a = ShardStream(manifest, {"big": 0.5, "small": 0.5}, seed=3, buffer=32)
    for _ in range(137):
        a.window(16)
    saved = a.state()
    expected = [a.batch(16, 4) for _ in range(20)]
    b = ShardStream(manifest, {"big": 0.5, "small": 0.5}, seed=3, buffer=32)
    b.load_state(saved)
    for (x1, y1), (x2, y2) in zip(expected, (b.batch(16, 4) for _ in range(20)), strict=True):
        assert (x1 == x2).all() and (y1 == y2).all()
    assert (x1[:, 1:] == y1[:, :-1]).all()
    with pytest.raises(ValueError):
        ShardStream(manifest, {"big": 1.0}, seed=4).load_state(saved)


def test_errors_and_ranks(manifest):
    with pytest.raises(ValueError, match="no shards"):
        ShardStream(manifest, {"big": 0.5, "code": 0.5})
    with pytest.raises(ValueError, match="holds"):
        ShardStream(manifest, {"small": 1.0}).window(5000)
    stream = ShardStream(manifest, {"big": 1.0}, buffer=1)
    ranks = [stream.for_rank(r, 2) for r in range(2)]
    files = [{p for p, _ in s.shards["big"]} for s in ranks]
    assert not files[0] & files[1] and files[0] | files[1] == {p for p, _ in stream.shards["big"]}
    with pytest.raises(ValueError, match="fewer"):
        ShardStream(manifest, {"small": 1.0}).for_rank(1, 2)


def test_a_buffer_of_one_reads_in_order(manifest):
    stream = ShardStream(manifest, {"big": 1.0}, buffer=1)
    first = stream.order("big", 0)[0]
    path, _ = stream.shards["big"][first]
    expected = np.fromfile(path, dtype=DTYPE)
    got = np.concatenate([stream.window(16)[1][:-1] for _ in range(10)])
    assert (got == expected[:160]).all()
    assert (stream.order("big", 0) != stream.order("big", 1)).any()
