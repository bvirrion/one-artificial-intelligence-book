"""The chapter's machinery without trained models: chains, families, the statistics, the
measures, coordinates from exact distances and the model's shapes."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import fold  # noqa: E402
import protein  # noqa: E402
import structure  # noqa: E402

FAM = protein.Family(2000)


def test_chain():
    pos = FAM.pos
    steps = np.linalg.norm(pos[1:] - pos[:-1], axis=1)
    assert np.allclose(steps, protein.BOND)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    gap = np.abs(np.arange(64)[:, None] - np.arange(64)[None])
    assert d[gap >= 3].min() > 4.5
    assert (FAM.contact == FAM.contact.T).all() and not FAM.contact.diagonal().any()
    assert np.allclose(FAM.J, FAM.J.transpose(1, 0, 3, 2))
    assert not FAM.J[~FAM.contact].any()


def test_samples():
    a, b = FAM.sample(64, 0), FAM.sample(64, 0, tree=False)
    assert a.shape == b.shape == (64, 64) and a.min() >= 0 and a.max() < protein.Q
    assert (FAM.sample(64, 0) == a).all()


def test_statistics():
    msa = FAM.sample(200, 0)
    fi, fij = protein.frequencies(msa)
    assert np.allclose(fi.sum(1), 1) and np.allclose(fij.sum((2, 3)), 1)
    mi = protein.mutual_information(msa)
    assert np.allclose(mi, mi.T) and (mi >= -1e-9).all()
    flat = msa.copy()
    flat[:, 5] = 3                                          # a column that never changes
    assert np.abs(protein.mutual_information(flat)[5]).max() < 1e-9
    s = np.array([[0, 0.3, 0.2], [0.3, 0, 0.1], [0.2, 0.1, 0]])
    rows, total = np.array([0.25, 0.2, 0.15]), 0.2
    assert np.allclose(protein.apc(s), s - np.outer(rows, rows) / total - np.diag(
        np.diag(s - np.outer(rows, rows) / total)))


def test_precision():
    contact = np.zeros((64, 64), bool)
    contact[0, 10] = contact[10, 0] = True
    score = np.zeros((64, 64))
    score[0, 10] = 1.0
    assert protein.precision(score, contact, top=1) == 1.0
    assert protein.precision(score, contact, top=2) == 0.5


def test_measures():
    rng = np.random.default_rng(0)
    r = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    r *= np.sign(np.linalg.det(r))
    moved = FAM.pos @ r.T + 5.0
    assert protein.kabsch_rmsd(moved, FAM.pos) < 1e-6
    mirror = FAM.pos * np.array([-1.0, 1.0, 1.0])
    assert protein.kabsch_rmsd(mirror, FAM.pos) > 1.0
    assert protein.kabsch_rmsd(mirror, FAM.pos, mirror=True) < 1e-6
    assert np.allclose(protein.lddt(mirror, FAM.pos), 1.0)
    assert protein.lddt(FAM.pos + rng.normal(0, 3, FAM.pos.shape), FAM.pos).mean() < 0.6


def test_coordinates_from_exact_distances():
    d = torch.tensor(np.linalg.norm(FAM.pos[:, None] - FAM.pos[None], axis=-1),
                     dtype=torch.float32)
    pos = structure.coordinates(d, torch.zeros(64, 64), steps=200)
    assert protein.kabsch_rmsd(pos, FAM.pos, mirror=True) < 0.1


def test_model_shapes():
    residue, pair = fold.features(FAM.sample(100, 0))
    assert residue.shape == (64, 22) and pair.shape == (64, 64, 11)
    assert np.allclose(pair[..., 0], pair[..., 0].T)
    torch.manual_seed(0)
    logits, h = fold.Folder()(torch.tensor(residue)[None], torch.tensor(pair)[None])
    assert logits.shape == (1, 64, 64, 9) and h.shape == (1, 64, 64)
    assert torch.allclose(logits, logits.transpose(1, 2))
    p = fold.contact_prob(logits[0])
    assert ((p >= 0) & (p <= 1)).all()
