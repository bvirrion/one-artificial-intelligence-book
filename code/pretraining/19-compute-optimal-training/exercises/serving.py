"""Exercise 7: the size that reaches one loss for the least total cost, training plus use, on a fine grid of sizes."""
import numpy as np
from lab.scaling import Law, compute_optimal

law = Law("hoffmann", dict(E=1.8172, A=482.01, a=0.3478, B=2085.43, b=0.3658), rmse=float("nan"), n=0)
p = law.params
P0, D0 = compute_optimal(law, 5.76e23)
target = law.predict(P0, D0)
sizes = np.geomspace(0.05 * P0, 2 * P0, 40001)
rest = target - p["E"] - p["A"] * sizes ** -p["a"]
ok = rest > 0
sizes, D = sizes[ok], (p["B"] / rest[ok]) ** (1 / p["b"])
for served in (1e12, 1e13, 1e14, 1e15):
    total = 6 * sizes * D + 2 * sizes * served
    i = int(np.argmin(total))
    print(f"served {served:.0e}: P {sizes[i] / P0:.3f} P0, {D[i] / sizes[i]:,.0f} tokens a parameter, "
          f"total {total[i] / (6 * P0 * D0):.3f} of the optimum's training, "
          f"{total[i] / (6 * P0 * D0 + 2 * P0 * served):.3f} of the compute-optimal model's total")
print(f"smallest size that reaches the loss: {sizes[0] / P0:.4f} P0")
