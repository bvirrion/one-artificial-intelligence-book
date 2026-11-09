"""Exercise 2: how many optimiser steps the CartPole budget makes, and how far Adam can move one weight in them."""
ENVS, T, STEPS, LR, EPOCHS, MINIBATCHES = 8, 128, 300_000, 2.5e-4, 4, 4
rollouts = STEPS // (ENVS * T)
updates = rollouts * EPOCHS * MINIBATCHES
reach = sum(LR * (1 - i / rollouts) for i in range(rollouts)) * EPOCHS * MINIBATCHES
print(f"rollouts {rollouts}, optimiser steps {updates}")
print(f"largest total move of one weight, about one learning rate per step, annealed: {reach:.3f}")
