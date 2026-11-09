from lab.scaling import Law, compute_optimal

PRINTED = {  # the floor form E + A/P^a + B/D^b, parameters as each paper prints them
    "Hoffmann, body": dict(E=1.69, A=406.4, a=0.34, B=410.7, b=0.28),
    "Hoffmann, TeX": dict(E=1.6934, A=406.4, a=0.3392, B=410.7, b=0.2849),  # the unrounded values, from the source
    "Besiroglu": dict(E=1.8172, A=482.01, a=0.3478, B=2085.43, b=0.3658),  # refitted to 240 points read off a figure
}
GOPHER = 5.76e23  # FLOPs of Gopher's training, the budget Chinchilla was given
for name, params in PRINTED.items():
    law = Law("hoffmann", params, rmse=float("nan"), n=0)
    print(f"{name}: P grows as C^{params['b'] / (params['a'] + params['b']):.3f}")
    for C in (1e21, GOPHER, 3.8e25):
        P, D = compute_optimal(law, C)
        print(f"  C {C:.2e}: P {P:9.3e}, D {D:9.3e}, {D / P:6.1f} tokens a parameter, loss {law.predict(P, D):.3f}")
    print(f"  Chinchilla, 7e10 on 1.4e12: loss {law.predict(7e10, 1.4e12):.3f}; "
          f"Gopher, 2.8e11 on 3e11: {law.predict(2.8e11, 3e11):.3f}")
print(f"Llama 3's own fit at 3.8e25: 4.02e11 on 1.655e13, {1.655e13 / 4.02e11:.1f} tokens a parameter; "
      f"trained: 4.05e11 on 1.56e13, {1.56e13 / 4.05e11:.1f}")
