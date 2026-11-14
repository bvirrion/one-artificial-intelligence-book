from copier import copier

for layers in (1, 2):
    model, history = copier(layers=layers, steps=4000)  # cached after the first run
    print(f"{layers} block(s): step " + " ".join(f"{s:5d}" for s, _, _ in history[::5]))
    print("  first copy     " + " ".join(f"{f:5.2f}" for _, f, _ in history[::5]))
    print("  second copy    " + " ".join(f"{c:5.2f}" for _, _, c in history[::5]))
