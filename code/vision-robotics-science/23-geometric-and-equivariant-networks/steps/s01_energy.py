"""Molecules of eight heavy atoms in 3D: relaxed once from lab.molgraphs's bonds, then shaken
into ten conformers each. Their energy is lab.molgraphs's exact pair energy, their forces its
gradient: generated, benign, and computed exactly."""
import mol3d

types, pos, energy, forces = mol3d.sample(1000, 0)
print("molecule 0:", " ".join("CNO"[t] for t in types[0]))
for k in range(3):
    x, f = pos[0, k], forces[0, k]
    print(f"  atom {k} at ({x[0]:+.2f}, {x[1]:+.2f}, {x[2]:+.2f}) A, "
          f"force ({f[0]:+.2f}, {f[1]:+.2f}, {f[2]:+.2f})")
net = forces[0].sum(0).abs().max()                      # 0 if the energy ignores a move
print(f"  energy {energy[0]:.3f}; forces summed over its atoms {net:.1e}")
print(f"1,000 conformers of 100 molecules: energy mean {energy.mean():.2f}, "
      f"spread {energy.std():.2f}, from {energy.min():.2f} to {energy.max():.2f}")
