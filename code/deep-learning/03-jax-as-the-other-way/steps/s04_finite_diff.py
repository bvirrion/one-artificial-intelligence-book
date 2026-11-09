import jax
import jax.numpy as jnp


def loss(params, x, y):
    pred = params["w"] * x + params["b"]
    return jnp.mean((pred - y) ** 2)


x = jnp.array([0.0, 1.0, 2.0, 3.0])
y = jnp.array([1.0, 3.0, 5.0, 7.0])
params = {"w": jnp.array(0.0), "b": jnp.array(0.0)}
print("loss", loss(params, x, y))
print("type", type(x).__name__, " dtype", x.dtype, " shape", x.shape)

grads = jax.grad(loss)(params, x, y)
print("grads", grads)
value, grads = jax.value_and_grad(loss)(params, x, y)
print("value", value, " same shape as params:", jax.tree.map(jnp.shape, grads))


def numeric(params, name, h):
    up = {**params, name: params[name] + h}
    down = {**params, name: params[name] - h}
    return (loss(up, x, y) - loss(down, x, y)) / (2 * h)


for h in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
    print(f"h={h:.0e}  dw {numeric(params, 'w', h):10.5f}  db {numeric(params, 'b', h):10.5f}")
