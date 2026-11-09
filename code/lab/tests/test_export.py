"""lab.export: the weight file's layout, its checks and the round trip, on small untrained models in tmp_path."""
import hashlib
import struct

import lab.export as export
import pytest
import torch
from lab.gpt import GPTConfig

CFG = GPTConfig(vocab_size=40, d=16, heads=2, layers=2, block_size=12, ff_mult=4)


@pytest.fixture
def model():
    return export.latency_model(CFG, seed=3)


@pytest.fixture(autouse=True)
def cache_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "cache_dir", lambda: tmp_path / "cache")


def test_order_covers_every_parameter_once(model):
    names = export.order(CFG)
    assert len(names) == len(set(names)) and set(names) == set(model.state_dict())
    assert sum(model.state_dict()[n].numel() for n in names) == export.floats(CFG)


def test_layout_and_size(model, tmp_path):
    path = export.export_weights(model, tmp_path / "m.oaiw")
    data = path.read_bytes()
    assert data[:6] == b"OAIW1\n" and struct.unpack_from("<6i", data, 6) == (40, 16, 2, 2, 12, 4)
    assert len(data) == 30 + 4 * export.floats(CFG) + 32
    assert data[-32:] == hashlib.sha256(data[:-32]).digest()
    first = model.state_dict()["token.weight"].flatten()[:3].tolist()
    assert list(struct.unpack_from("<3f", data, 30)) == pytest.approx(first, abs=0)
    header = export.read_header(path)
    assert header["bytes"] == len(data) and header["sha256"] == data[-32:].hex()


def test_round_trip_is_exact(model, tmp_path):
    back = export.load_exported(export.export_weights(model, tmp_path / "m.oaiw"))
    for name, value in model.state_dict().items():
        assert torch.equal(value, back.state_dict()[name]), name


def test_default_name_is_the_digest_and_a_new_model_is_a_new_file(model):
    path = export.export_weights(model)
    assert path.parent == export.engine_dir() and path.name == export.read_header(path)["sha256"][:12] + ".oaiw"
    other = export.export_weights(export.latency_model(CFG, seed=4))
    assert other != path and path.exists()


def test_link_points_at_the_file(model):
    path = export.export_weights(model)
    link = export.link(path, "base.oaiw")
    assert link.is_symlink() and link.resolve() == path.resolve()
    newer = export.export_weights(export.latency_model(CFG, seed=4))
    assert export.link(newer, "base.oaiw").resolve() == newer.resolve()


@pytest.mark.parametrize("damage,message", [
    (lambda d: d[:1000], "the header says"),
    (lambda d: d + b"\0", "the header says"),
    (lambda d: b"OAIW2\n" + d[6:], "not an OAIW1 file"),
    (lambda d: d[:100] + bytes([d[100] ^ 1]) + d[101:], "digest does not match"),
    (lambda d: d[:20], "too short"),
])
def test_read_header_refuses_damage(model, tmp_path, damage, message):
    path = export.export_weights(model, tmp_path / "m.oaiw")
    path.write_bytes(damage(path.read_bytes()))
    with pytest.raises(ValueError, match=message):
        export.read_header(path)


def test_swapped_names_load_but_differ(model, tmp_path):
    names = export.order(CFG)
    k, v = names.index("blocks.0.attention.key.weight"), names.index("blocks.0.attention.value.weight")
    names[k], names[v] = names[v], names[k]
    back = export.load_exported(export.export_weights(model, tmp_path / "s.oaiw", names=names))
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        assert not torch.allclose(model(ids), back(ids))


def test_vocab_file():
    class Tok:
        vocab_size = 3
        vocab = [b"a", b"bc", b""]

    data = export.export_vocab(Tok()).read_bytes()
    assert data == struct.pack("<i", 3) + struct.pack("<i", 1) + b"a" + struct.pack("<i", 2) + b"bc" + struct.pack("<i", 0)


def test_latency_model_is_fixed_and_leaves_the_global_seed(model):
    torch.manual_seed(0)
    before = torch.rand(1)
    torch.manual_seed(0)
    again = export.latency_model(CFG, seed=3)
    assert torch.equal(torch.rand(1), before)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), again.state_dict().values(), strict=True))
