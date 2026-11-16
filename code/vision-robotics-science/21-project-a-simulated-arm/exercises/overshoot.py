"""Exercise 4: where the policy's pushes end. The policy on the 100 starts, nominal, with the
heavier block and with more friction, and the policy trained with a randomised camera; each
block's final error signed along its push, so that a positive error is past the mark (not
cached: about three minutes each)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import cell  # noqa: E402
import numpy as np  # noqa: E402
import policy  # noqa: E402
import torch  # noqa: E402

fixed, moved = policy.trained(), policy.trained(shift=0.03)
for name, pol, change in (("nominal", fixed, {}), ("heavier", fixed, {"mass": 1.3}),
                          ("friction", fixed, {"mu": 1.5}), ("randomised", moved, {})):
    starts = [cell.Start(s) for s in cell.STARTS]
    cells = [cell.Cell(st, seed=k, **change) for k, st in enumerate(starts)]
    g, queue = torch.Generator().manual_seed(0), {}
    for _ in range(cell.STEPS):                             # as acceptance.run does
        ask = [i for i in range(len(cells)) if not queue.get(i)]
        if ask:
            obs = [cells[i].observe() for i in ask]
            chunk = pol.chunk(np.stack([o[0] for o in obs]),
                              np.stack([o[1] for o in obs]).astype(np.float32), g)
            for i, c in zip(ask, chunk, strict=True):
                queue[i] = list(c[:policy.EXECUTE])
        for i, c in enumerate(cells):
            c.act(queue[i].pop(0))
    signed = np.array([(c.scene.block_x - st.mark) * np.sign(st.mark - st.block)
                       for c, st in zip(cells, starts, strict=True)])
    pushed = np.array([abs(c.scene.block_x - st.block)
                       for c, st in zip(cells, starts, strict=True)])
    past, short = signed >= cell.TOL, signed <= -cell.TOL
    on = (abs(signed) < cell.TOL).sum()
    print(f"{name:10s}: {on:2d} on the mark, {past.sum():2d} past it (median "
          f"{100 * np.median(signed[past]):.1f} cm), {short.sum():2d} short of it, "
          f"{(pushed < 0.01).sum():2d} never pushed")
