"""The property: lab.molgraphs's Hueckel-style gap, from the eigenvalues of the atoms'
on-site energies minus the adjacency matrix. A chain of four carbons first, then the
gaps of the chapter's 10,000 molecules."""
import mols
import numpy as np
import runs
from lab import molgraphs

chain = mols.parse("CCCC")
levels = np.linalg.eigvalsh(-molgraphs.adjacency(chain))
print("four carbons in a chain, levels:", " ".join(f"{e:+.3f}" for e in levels),
      f"gap {molgraphs.huckel_gap(chain):.3f}")
graphs, gap = runs.data()
sizes = np.array([g.n for g in graphs])
print(f"{len(graphs):,} molecules of {sizes.min()} to {sizes.max()} heavy atoms; "
      f"{len({mols.canonical(g) for g in graphs}):,} distinct")
q = np.quantile(gap, [0.1, 0.5, 0.9])
print(f"gap: mean {gap.mean():.3f}, spread {gap.std():.3f}; deciles 10/50/90: "
      f"{q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}; exactly 0: {np.mean(gap < 1e-9):.1%}")
