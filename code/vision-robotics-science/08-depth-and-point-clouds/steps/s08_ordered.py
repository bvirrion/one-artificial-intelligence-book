"""A classifier of point clouds that reads the points in order: one MLP over the 128
points written one after the other. Scored on 500 new clouds as listed, lowest point
first, and with their points shuffled, which changes nothing about the shapes."""
from pointnets import accuracy, trained
from shapes import SHAPES, clouds, shuffled

model = trained(net="mlp")
x, y = clouds(500, seed=2)
print(f"{len(SHAPES)} shapes {SHAPES}; trained in {model.seconds:.0f} s")
print(f"points in height order: accuracy {accuracy(model, x, y):.3f}")
print(f"the same points shuffled: accuracy {accuracy(model, shuffled(x), y):.3f}")
