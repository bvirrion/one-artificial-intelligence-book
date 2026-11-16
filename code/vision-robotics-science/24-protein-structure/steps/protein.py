"""Ch. 24's generated proteins: chains, their contacts, families of sequences evolved under a
Potts model on those contacts, and the measures of the chapter. Everything is generated; a
chain is a compact walk of residues 3.8 A apart, not a real fold, and the letters follow
couplings invented for teaching, not real chemistry.

    make_chain(seed, length=64) -> (length, 3) positions in angstroms
    contacts(pos, cutoff=8.0) -> (L, L) bool, pairs closer than cutoff
    Family(seed, length=64): .pos, .contact, .h (L, q), .J (L, L, q, q), the couplings on
        the contacts only; .sample(n, seed, tree=True) -> (n, L) int, letters 0 to 19
    one_hot(msa); weights(msa) -> each sequence's weight 1 / (sequences >= 80 % identical)
    frequencies(msa) -> (f_i, f_ij), reweighted, pairs shrunk toward independence
    mutual_information(msa) -> (L, L); apc(score) -> score - the average product correction
    pseudolikelihood(msa, steps=150) -> (L, L) coupling norms, from a fit of h and J
    precision(score, contact, top=None, sep=6) -> share of the top L/5 pairs that touch
    kabsch_rmsd(a, b) -> RMSD after the best rotation and shift; lddt(pred, true) -> per residue
"""
import numpy as np
import torch

AMINO = "ACDEFGHIKLMNPQRSTVWY"
Q = len(AMINO)
BOND = 3.8                                                  # A between neighbouring residues
SEP = 6                                                     # pairs nearer in the chain ignored


def make_chain(seed, length=64, pull=0.5):
    """A compact self-avoiding walk: each step 3.8 A, turning by 50-90 degrees, pulled a
    little toward the chain's centre, never within 4.5 A of an earlier residue."""
    rng = np.random.default_rng([seed, 24])
    while True:
        pos, d = [np.zeros(3)], np.array([1.0, 0.0, 0.0])
        for _ in range(length - 1):
            for _ in range(200):
                u = rng.normal(size=3)
                u -= u.dot(d) * d
                u /= np.linalg.norm(u)
                turn = np.radians(rng.uniform(50, 90))
                new = np.cos(turn) * d + np.sin(turn) * u
                centre = np.mean(pos, 0) - pos[-1]
                if np.linalg.norm(centre) > 1e-6:
                    new = new + pull * centre / np.linalg.norm(centre)
                new /= np.linalg.norm(new)
                p = pos[-1] + BOND * new
                if len(pos) < 3 or np.linalg.norm(np.array(pos[:-2]) - p, axis=1).min() > 4.5:
                    pos.append(p)
                    d = new
                    break
            else:
                break
        if len(pos) == length:
            x = np.array(pos)
            return x - x.mean(0)


def contacts(pos, cutoff=8.0):
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    return (d < cutoff) & ~np.eye(len(pos), dtype=bool)


class Family:
    """A protein family: one chain, and couplings between the letters of every pair of
    residues in contact, which decide which sequences evolution keeps."""

    def __init__(self, seed, length=64, strength=0.4):
        rng = np.random.default_rng([seed, 2400])
        self.seed, self.length = seed, length
        self.pos = make_chain(seed, length)
        self.contact = contacts(self.pos)
        self.h = rng.normal(0, 1.0, (length, Q))
        self.J = np.zeros((length, length, Q, Q))
        for i, j in zip(*np.nonzero(np.triu(self.contact)), strict=True):
            coupling = rng.normal(0, strength, (Q, Q))
            self.J[i, j], self.J[j, i] = coupling, coupling.T
        self.near = [np.nonzero(self.contact[i])[0] for i in range(length)]

    def _sweep(self, s, rng, rate=1.0):
        """One Gibbs sweep over the residues; with rate < 1 each residue is resampled only
        with that probability, a few mutations rather than a fresh sequence."""
        n = len(s)
        for i in range(self.length):
            logit = np.tile(self.h[i], (n, 1))
            for j in self.near[i]:
                logit += self.J[i, j][:, s[:, j]].T
            logit -= logit.max(1, keepdims=True)
            p = np.exp(logit)
            p /= p.sum(1, keepdims=True)
            new = (p.cumsum(1) > rng.random((n, 1))).argmax(1)
            keep = rng.random(n) >= rate
            s[:, i] = np.where(keep, s[:, i], new)
        return s

    def sample(self, n, seed, tree=True, mutation=0.2, sweeps=60):
        """n sequences. With tree=True, as evolution makes them: one ancestor drawn after
        `sweeps` Gibbs sweeps, then generations in which every sequence is copied and each
        copy mutates, a share `mutation` of its residues redrawn under the couplings, until
        there are n; relatives share the mutations of their common ancestors. With
        tree=False, n independent draws, an ideal no real family is."""
        rng = np.random.default_rng([self.seed, seed, 7])
        s = rng.integers(0, Q, (1 if tree else n, self.length))
        for _ in range(sweeps):
            s = self._sweep(s, rng)
        while len(s) < n:
            s = self._sweep(np.concatenate([s, s]), rng, rate=mutation)
        return s[rng.permutation(len(s))[:n]]


def one_hot(msa):
    return np.eye(Q)[msa]                                   # (N, L, q)


def weights(msa, identity=0.8):
    same = (msa[:, None] == msa[None]).mean(-1) >= identity
    return 1.0 / same.sum(1)


def frequencies(msa, shrink=0.1):
    """Single and pair letter frequencies, each sequence weighted by 1 / its near copies; the
    pair frequencies shrunk by `shrink` toward the product of the single ones, the value
    they would have if the columns were independent, so that few sequences do not make
    every pair look coupled."""
    w = weights(msa)
    x = one_hot(msa).reshape(len(msa), -1)
    neff, length = w.sum(), msa.shape[1]
    fi = (w[:, None] * x).sum(0) / neff
    fij = (1 - shrink) * (x * w[:, None]).T @ x / neff + shrink * np.outer(fi, fi)
    fi = fi.reshape(length, Q)
    fij = fij.reshape(length, Q, length, Q).transpose(0, 2, 1, 3)
    for i in range(length):                                 # a column with itself
        fij[i, i] = np.diag(fi[i])
    return fi, fij


def mutual_information(msa):
    fi, fij = frequencies(msa)
    expect = fi[:, None, :, None] * fi[None, :, None, :]
    ratio = np.divide(fij, expect, out=np.ones_like(fij), where=fij > 0)
    mi = (fij * np.log(ratio)).sum((2, 3))
    np.fill_diagonal(mi, 0)
    return mi


def apc(score):
    """The average product correction: subtract from each pair the product of its two rows'
    means over the whole matrix's mean, the part shared by every pair involving i or j."""
    s = score.copy()
    np.fill_diagonal(s, 0)
    length = len(s)
    row = s.sum(1) / (length - 1)
    total = s.sum() / (length * (length - 1))
    out = s - np.outer(row, row) / total
    np.fill_diagonal(out, 0)
    return out


def pseudolikelihood(msa, steps=150, l2=0.01, seed=0):
    """Fit fields and couplings so that each residue's letter is predicted from all the others,
    by Adam on the mean log-likelihood; return the norm of each pair's couplings, zero-sum."""
    torch.manual_seed(seed)
    n, length = msa.shape
    w = torch.tensor(weights(msa), dtype=torch.float32)
    x = torch.tensor(one_hot(msa).reshape(n, -1), dtype=torch.float32)
    target = torch.tensor(msa)
    h = torch.zeros(length, Q, requires_grad=True)
    J = torch.zeros(length * Q, length * Q, requires_grad=True)
    block = torch.kron(1 - torch.eye(length), torch.ones(Q, Q))   # no residue with itself
    opt = torch.optim.Adam([h, J], lr=0.05)
    for _ in range(steps):
        coupling = (J + J.T) / 2 * block
        logit = (x @ coupling).reshape(n, length, Q) + h
        loss = torch.nn.functional.cross_entropy(logit.reshape(-1, Q), target.reshape(-1),
                                                 reduction="none").reshape(n, length).sum(1)
        loss = (w * loss).sum() / w.sum() + l2 * (coupling ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    c = ((J + J.T) / 2 * block).detach().reshape(length, Q, length, Q).permute(0, 2, 1, 3)
    c = c - c.mean(2, keepdim=True) - c.mean(3, keepdim=True) + c.mean((2, 3), keepdim=True)
    return c.norm(dim=(2, 3)).numpy()


def precision(score, contact, top=None, sep=SEP):
    """Of the `top` highest-scoring pairs at least `sep` apart in the chain (L / 5 by
    default), the share that are in contact."""
    length = len(score)
    i, j = np.triu_indices(length, sep)
    top = top or length // 5
    best = np.argsort(-score[i, j], kind="stable")[:top]
    return float(contact[i[best], j[best]].mean())


def kabsch_rmsd(a, b, mirror=False):
    """RMSD between two sets of points after the rotation (and shift) that best lays a on b;
    with mirror=True a reflection is allowed too."""
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    if not mirror and np.linalg.det(u @ vt) < 0:
        u[:, -1] = -u[:, -1]
    return float(np.sqrt((((a @ u @ vt) - b) ** 2).sum(1).mean()))


def lddt(pred, true, radius=15.0, sep=1):
    """Per-residue lDDT: for every pair within `radius` in the true structure, whether the
    predicted distance is within 0.5, 1, 2 and 4 A of the true one; the share preserved,
    averaged over the four thresholds. No superposition is needed."""
    dt = np.linalg.norm(true[:, None] - true[None], axis=-1)
    dp = np.linalg.norm(pred[:, None] - pred[None], axis=-1)
    length = len(true)
    far = np.abs(np.arange(length)[:, None] - np.arange(length)[None]) >= sep
    use = (dt < radius) & far & ~np.eye(length, dtype=bool)
    err = np.abs(dt - dp)
    kept = np.mean([(err < t) for t in (0.5, 1.0, 2.0, 4.0)], axis=0)
    return (kept * use).sum(1) / np.maximum(use.sum(1), 1)
