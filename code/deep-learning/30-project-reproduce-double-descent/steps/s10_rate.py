from s03_network import run

print("squared error, seed 0, 6,000 steps")
print("learning rate   width   training error   training loss   test error")
for lr in (1e-3, 1e-2, 3e-2):
    for w in (10, 50, 400):
        end = run(w, kind="mse", lr=lr)[6_000]
        print(f"{lr:13g}{w:8d}{end['train_error']:17.3f}{end['train_loss']:16.4f}"
              f"{end['test_error']:13.3f}")
