"""Exercise 3: gradient steps and products with F per run, for s02/s09 and for s06."""
batches, epochs, minibatches, cg = 60, 10, 4, 10
print(f"s09: {batches * epochs * minibatches} Adam steps on the policy, each on {1024 // minibatches} moves")
print(f"s06: {batches} policy steps; {batches * (cg + 1)} Fisher-vector products (10 in CG, 1 for the step length)")
print(f"moves per run: {batches * 1024}")
