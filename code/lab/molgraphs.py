"""Molecule-like graphs, generated: Book 14, chapters 22 to 30.

A molecule here is a graph of heavy atoms, C, N and O, joined by single and double bonds
under the valence rules (4, 3 and 2), N and O bonded only to C, with the hydrogens each
atom still needs counted on it rather than drawn. Positions in 3D come from relaxing
springs on the bonds, so that bonded atoms sit 1.5 A apart and others further. The
properties are exact functions of the graph or the positions, invented for teaching and
computed in milliseconds: they are not measurements of real chemistry, and nothing here
models toxicity or biological activity.

    Graph(atoms, bonds, positions=None, seed=0): atoms (n,) of "C", "N", "O"; bonds
        (m, 3) int rows (i, j, order) with i < j; .positions (n, 3) in angstroms, relaxed
        from the seed on first use
    make_molecule(seed, n_atoms=None, rings=None) -> Graph
    make_dataset(n, seed, prop="gap", n_atoms=None) -> (graphs, targets (n,) float)
    hydrogens(g); degree(g); adjacency(g); features(g) -> (n, 7) float32
    batch(graphs) -> x (N, 7), edge_index (2, 2E) both directions, batch_index (N,)
    scatter_sum(src, index, n) -> (n, ...) the rows of src summed by index (torch)
    permute(g, order) -> the same molecule with its atoms renumbered
    huckel_gap(g); ring_count(g); pair_energy(atoms, positions); PROPERTIES
"""
import numpy as np
import torch

ELEMENTS = ("C", "N", "O")
VALENCE = {"C": 4, "N": 3, "O": 2}
SHARE = (0.7, 0.15, 0.15)                   # how often each element is drawn
ONSITE = {"C": 0.0, "N": -0.5, "O": -1.0}   # Hueckel diagonal, in units of |beta|
FEATURES = 7                                # one-hot element (3), hydrogens, degree, ring, 1


class Graph:
    """A molecule. Its positions are relaxed on first use, from their own seed, and its atom
    features computed once."""

    def __init__(self, atoms, bonds, positions=None, seed=0):
        self.atoms, self.bonds = np.asarray(atoms), np.asarray(bonds, int).reshape(-1, 3)
        self._positions, self._seed, self._features = positions, seed, None
        self._parent = None                     # (graph, order) for a renumbered copy

    @property
    def n(self):
        return len(self.atoms)

    @property
    def positions(self):
        if self._positions is None and self._parent is not None:
            parent, order = self._parent
            self._positions = parent.positions[order]
        if self._positions is None:
            rng = np.random.default_rng([self._seed, 1])
            self._positions = _relax(self.n, self.bonds, rng)
        return self._positions


def _rows(bonds):
    """Bonds as sorted (i, j, order) rows with i < j."""
    rows = sorted((min(a, b), max(a, b), o) for a, b, o in bonds)
    return np.array(rows, int).reshape(-1, 3)


def _free(atoms, bonds, i):
    used = sum(o for a, b, o in bonds if i in (a, b))
    return VALENCE[atoms[i]] - used


def _distances(n, bonds):
    """Graph distances by breadth-first search from every atom."""
    near = [[] for _ in range(n)]
    for a, b, _ in bonds:
        near[a].append(b)
        near[b].append(a)
    out = np.full((n, n), n + 1)
    for s in range(n):
        out[s, s], front = 0, [s]
        while front:
            nxt = []
            for u in front:
                for v in near[u]:
                    if out[s, v] > out[s, u] + 1:
                        out[s, v] = out[s, u] + 1
                        nxt.append(v)
            front = nxt
    return out


def _relax(n, bonds, rng, steps=400):
    """Positions from springs: bonds at 1.5 A (double bonds 1.34), atoms two bonds apart at
    2.5 A, and every other pair pushed apart below 3 A; gradient descent from random."""
    d = _distances(n, bonds)
    target = np.where(d == 2, 2.5, 3.0)
    for a, b, o in bonds:
        target[a, b] = target[b, a] = 1.34 if o == 2 else 1.5
    spring = (d <= 2) & (d > 0)
    x = rng.normal(0, 1.5, (n, 3))
    for _ in range(steps):
        diff = x[:, None] - x[None]
        r = np.linalg.norm(diff, axis=-1) + np.eye(n)
        stretch = np.where(spring | (r < target), r - target, 0.0) * (d > 0)
        x -= 0.1 * ((stretch / r)[..., None] * diff).sum(1)
    return x - x.mean(0)


def make_molecule(seed, n_atoms=None, rings=None):
    """A random tree of heavy atoms that obeys the valences, closed into `rings` rings of five
    or six atoms where the valences allow, with some single bonds made double."""
    rng = np.random.default_rng(seed)
    n = int(n_atoms or rng.integers(5, 16))
    atoms, bonds = ["C"], []
    while len(atoms) < n:
        element = str(rng.choice(ELEMENTS, p=SHARE))
        open_ = [i for i in range(len(atoms)) if _free(atoms, bonds, i) > 0
                 and (element == "C" or atoms[i] == "C")]      # no N-N, N-O or O-O bonds
        if not open_:
            element = "C"
            open_ = [i for i in range(len(atoms)) if _free(atoms, bonds, i) > 0]
        if not open_:
            break
        atoms.append(element)
        bonds.append((int(rng.choice(open_)), len(atoms) - 1, 1))
    n = len(atoms)
    want = int(rng.integers(0, 3) if rings is None else rings)
    for _ in range(want):
        d = _distances(n, bonds)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if d[i, j] in (4, 5)
                 and _free(atoms, bonds, i) > 0 and _free(atoms, bonds, j) > 0
                 and "C" in (atoms[i], atoms[j])]
        if not pairs:
            break
        i, j = pairs[int(rng.integers(len(pairs)))]
        bonds.append((i, j, 1))
    for k in rng.permutation(len(bonds)):
        a, b, o = bonds[k]
        if rng.random() < 0.3 and _free(atoms, bonds, a) > 0 and _free(atoms, bonds, b) > 0:
            bonds[k] = (a, b, 2)
    return Graph(atoms, _rows(bonds), seed=seed)


def hydrogens(g):
    atoms, bonds = list(g.atoms), [tuple(b) for b in g.bonds]
    return np.array([_free(atoms, bonds, i) for i in range(g.n)])


def degree(g):
    return np.bincount(g.bonds[:, :2].ravel(), minlength=g.n)


def adjacency(g):
    a = np.zeros((g.n, g.n))
    a[g.bonds[:, 0], g.bonds[:, 1]] = a[g.bonds[:, 1], g.bonds[:, 0]] = 1.0
    return a


def in_ring(g):
    """Whether each atom lies on a ring: an atom is on a ring if removing one of its bonds
    leaves its two ends still connected."""
    out = np.zeros(g.n, bool)
    for k, (a, b, _) in enumerate(g.bonds):
        rest = np.delete(g.bonds, k, 0)
        if _distances(g.n, rest)[a, b] <= g.n:
            out[a] = out[b] = True
    return out


def features(g):
    """Per atom: the element one-hot, its hydrogen count, its degree, whether it is on a ring,
    and a constant 1."""
    if g._features is not None:
        return g._features
    onehot = (g.atoms[:, None] == np.array(ELEMENTS)[None]).astype(float)
    cols = [onehot, hydrogens(g)[:, None], degree(g)[:, None], in_ring(g)[:, None],
            np.ones((g.n, 1))]
    g._features = np.concatenate(cols, 1).astype(np.float32)
    return g._features


def permute(g, order):
    """The same molecule with atom order[k] renamed k."""
    order = np.asarray(order)
    new = np.empty(g.n, int)
    new[order] = np.arange(g.n)
    bonds = _rows((new[a], new[b], o) for a, b, o in g.bonds)
    out = Graph(g.atoms[order], bonds, seed=g._seed)
    out._parent = (g, order)                    # positions, when asked for, are g's renumbered
    return out


def ring_count(g):
    """Independent rings: bonds minus atoms plus one, for a connected molecule."""
    return int(len(g.bonds) - g.n + 1)


def huckel_gap(g):
    """A Hueckel-style gap: the eigenvalues of diag(onsite) - A over the heavy atoms, filled
    from the lowest with one electron per atom, two per level; the gap between the highest
    filled level and the next, in units of |beta|."""
    h = np.diag([ONSITE[a] for a in g.atoms]) - adjacency(g)
    e = np.linalg.eigvalsh(h)
    k = (g.n + 1) // 2
    return float(e[k] - e[k - 1]) if k < g.n else 0.0


def pair_energy(atoms, positions):
    """A Morse energy summed over every pair of atoms: wells of depth 1 at the bond length for
    pairs, softer for unlike elements. A function of the distances only, so rotating or moving
    the molecule leaves it unchanged."""
    atoms, x = np.asarray(atoms), np.asarray(positions, float)
    r = np.linalg.norm(x[:, None] - x[None], axis=-1)
    depth = np.where(atoms[:, None] == atoms[None], 1.0, 0.8)
    i, j = np.triu_indices(len(atoms), 1)
    well = depth[i, j] * (1 - np.exp(-1.5 * (r[i, j] - 1.5))) ** 2 - depth[i, j]
    return float(well.sum())


PROPERTIES = {"gap": huckel_gap, "rings": ring_count,
              "energy": lambda g: pair_energy(g.atoms, g.positions)}


def make_dataset(n, seed, prop="gap", n_atoms=None):
    """n molecules from seeds seed * 1_000_003 + k, and the property of each."""
    graphs = [make_molecule(seed * 1_000_003 + k, n_atoms) for k in range(n)]
    return graphs, np.array([PROPERTIES[prop](g) for g in graphs], float)


def batch(graphs):
    """Many graphs as one: their atoms' features stacked, their bonds in both directions with
    the atoms renumbered, and for each atom the index of its graph."""
    xs, edges, index, offset = [], [], [], 0
    for k, g in enumerate(graphs):
        xs.append(features(g))
        e = g.bonds[:, :2].T + offset
        edges.append(np.concatenate([e, e[::-1]], 1))
        index.append(np.full(g.n, k))
        offset += g.n
    return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(edges, 1)),
            torch.from_numpy(np.concatenate(index)))


def scatter_sum(src, index, n):
    """out[k] = the sum of src[i] over every i with index[i] = k."""
    out = torch.zeros((n, *src.shape[1:]), dtype=src.dtype)
    return out.index_add_(0, index, src)
