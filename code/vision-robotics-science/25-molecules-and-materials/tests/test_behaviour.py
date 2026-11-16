"""The chapter's machinery without a trained model: strings written and read back, the
canonical form, the parser's errors, fingerprints, scaffolds and splits, the mutations of
the search, and the lattice's energies."""
import sys
from pathlib import Path

import numpy as np
import pytest
from lab import molgraphs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import lattice  # noqa: E402
import mols  # noqa: E402
import search  # noqa: E402

GRAPHS = [molgraphs.make_molecule(seed) for seed in range(60)]


def _same(a, b):
    return (sorted(a.atoms) == sorted(b.atoms) and len(a.bonds) == len(b.bonds)
            and sorted(molgraphs.hydrogens(a)) == sorted(molgraphs.hydrogens(b)))


def test_written_strings_read_back_as_the_same_molecule():
    for g in GRAPHS:
        back = mols.parse(mols.write(g))
        assert _same(g, back) and mols.canonical(back) == mols.canonical(g)


def test_canonical_form_ignores_the_numbering():
    rng = np.random.default_rng(0)
    for g in GRAPHS[:30]:
        order = rng.permutation(g.n)
        assert mols.canonical(molgraphs.permute(g, order)) == mols.canonical(g)


@pytest.mark.parametrize(("text", "why"), [("C1CC", "unfinished"), ("C(C", "unfinished"),
                                           ("O=O=C", "valence"), ("C)C", "grammar"),
                                           ("N(C)(C)(C)C", "valence")])
def test_the_parser_names_what_is_wrong(text, why):
    with pytest.raises(ValueError, match=why):
        mols.parse(text)
    assert not mols.valid(text)


def test_benzene_like_ring_is_valid():
    assert mols.valid("C1=CC=CC=C1")
    g = mols.parse("C1=CC=CC=C1")
    assert g.n == 6 and list(molgraphs.hydrogens(g)) == [1] * 6


def test_fingerprints_are_invariant_and_distinguish_molecules():
    g = GRAPHS[6]
    bits = mols.fingerprint(g)
    assert bits.shape == (1024,) and set(np.unique(bits)) <= {0.0, 1.0}
    assert np.array_equal(bits, mols.fingerprint(molgraphs.permute(g, np.arange(g.n)[::-1])))
    assert not np.array_equal(bits, mols.fingerprint(GRAPHS[7]))
    assert mols.fingerprint(g, radius=0).sum() <= bits.sum()


def test_scaffolds_drop_side_chains_and_chains_have_none():
    assert mols.scaffold(mols.parse("CCCC")) == ""
    ring = mols.scaffold(mols.parse("C1CCCC1"))
    assert ring and mols.scaffold(mols.parse("C1CCCC1CCO")) == ring


def test_scaffold_split_keeps_each_scaffold_on_one_side():
    train, test = mols.scaffold_split(GRAPHS)
    assert len(set(train) & set(test)) == 0 and len(train) + len(test) == len(GRAPHS)
    seen = {mols.scaffold(GRAPHS[i]) for i in train}
    assert not any(mols.scaffold(GRAPHS[i]) in seen for i in test)


def test_mutations_keep_every_valence():
    rng = np.random.default_rng(1)
    made = 0
    for g in GRAPHS[:40]:
        for _ in range(5):
            m = search.mutate(g, rng)
            if m is not None:
                made += 1
                assert mols.valid(mols.write(m))
    assert made > 100


def test_lattice_energies_count_four_neighbours_everywhere():
    kinds = lattice.cell(0)
    e = lattice.energies(kinds)
    assert e.shape == (lattice.SIDE ** 2,)
    same = np.zeros(lattice.SIDE ** 2, int)
    assert np.allclose(lattice.energies(same), lattice.ONSITE[0] + 2 * lattice.PAIR[0, 0])
    assert lattice.edges(True).shape[1] // 2 == 2 * lattice.SIDE ** 2
    assert lattice.edges(False).shape[1] // 2 == 2 * lattice.SIDE * (lattice.SIDE - 1)
    assert list(np.bincount(lattice.border())) == [16, 16, 4]
