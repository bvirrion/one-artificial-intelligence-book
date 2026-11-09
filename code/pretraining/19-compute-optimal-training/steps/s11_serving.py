from lab.scaling import Law, compute_optimal

law = Law("hoffmann", dict(E=1.8172, A=482.01, a=0.3478, B=2085.43, b=0.3658), rmse=float("nan"), n=0)
P0, D0 = compute_optimal(law, 5.76e23)  # Besiroglu's law at Gopher's budget
target = law.predict(P0, D0)


def tokens_for(P, loss):
    """The tokens a model of P parameters needs to reach the loss under the law; inf if it never does."""
    rest = loss - law.params["E"] - law.params["A"] * P ** -law.params["a"]
    return (law.params["B"] / rest) ** (1 / law.params["b"]) if rest > 0 else float("inf")


SERVED = (1e12, 1e13, 1e14)  # tokens generated in use; a forward pass costs about 2P FLOPs a token
print(f"target loss {target:.3f}, reached at the compute optimum by P {P0:.3e} on D {D0:.3e}")
print(f"{'P/P0':>6s}{'D/P':>9s}{'training':>11s}" + "".join(f"{'served ' + f'{s:.0e}':>15s}" for s in SERVED))
for scale in (0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0):
    P = scale * P0
    D = tokens_for(P, target)
    train = 6 * P * D
    print(f"{scale:6.1f}{D / P:9.0f}{train / (6 * P0 * D0):11.3f}"
          + "".join(f"{(train + 2 * P * s) / (6 * P0 * D0):15.3f}" for s in SERVED))
