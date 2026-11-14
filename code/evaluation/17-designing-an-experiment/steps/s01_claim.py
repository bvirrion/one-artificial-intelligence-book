from recipe import NEW, OLD, train

old, new = train(OLD, seed=0), train(NEW, seed=0)
print(f"old recipe, seed 0: validation accuracy {old:.3f}")
print(f"new recipe, seed 0: validation accuracy {new:.3f}")
print(f"gain: {100 * (new - old):+.1f} points on 300 images "
      f"({round(300 * (new - old))} more right)")
