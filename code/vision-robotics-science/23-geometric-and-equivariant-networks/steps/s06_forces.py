"""Forces as minus the gradient of the invariant energy: equivariant without being asked,
and compared with the true forces; then the MLP's forces, for contrast."""
import equitests
import mol3d
import nets3d

types, pos, _, forces = mol3d.sample(500, 1)
net, mlp = nets3d.train("distance", 1_000), nets3d.train("mlp", 10_000, augment=True)
for name, model in (("distances", net), ("MLP, rotated copies", mlp)):
    predicted = nets3d.forces(model, types, pos).detach()
    error = (predicted - forces).norm(dim=-1).mean()
    gap = equitests.equivariance_gap(lambda t, p, m=model: nets3d.forces(m, t, p).detach(),
                                     types, pos)
    print(f"{name:20s}: force error {error:.3f} of {forces.norm(dim=-1).mean():.3f} per "
          f"atom, equivariance gap {gap:.1e}")
