"""The highest value a task allows, with and without its time limit."""

for gamma in (0.9, 0.95, 0.99, 0.999):
    print(f"gamma {gamma}: forever {1 / (1 - gamma):8.1f}, limit 500 {(1 - gamma**500) / (1 - gamma):8.2f}")
print(f"Catch, gamma 0.99, from the start: {0.99**8:.4f}")
