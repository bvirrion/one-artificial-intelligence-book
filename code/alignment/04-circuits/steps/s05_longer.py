from copier import copier

model, history = copier(layers=2, steps=4000)  # cached after the first run
print("step   first copy   second copy   (loss on held-out windows, nats)")
for step, first, second in history[::2]:  # every 200 steps
    print(f"{step:4d}   {first:10.2f}   {second:11.2f}")
