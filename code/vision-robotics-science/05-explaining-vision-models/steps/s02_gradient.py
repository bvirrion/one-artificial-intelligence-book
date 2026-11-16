"""Gradient saliency: the gradient of the predicted class's logit with respect to each
pixel. The image and the size of its gradient, both averaged over 2 x 2 cells and drawn as
characters by explain.draw."""
from explain import data, draw, gradient, trained

model = trained()
_, _, vx, vy = data()
x, c = vx[:1], model(vx[:1]).argmax(1)
g = gradient(model, x, c)
print("image:")
draw(x[0, 0])
print(f"gradient (largest {g.abs().max():.3f}, at {divmod(int(g.abs().argmax()), 28)}):")
draw(g[0, 0])
