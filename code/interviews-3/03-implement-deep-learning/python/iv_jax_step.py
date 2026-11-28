import jax
import jax.numpy as jnp


def init(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)  # one key per layer, never reused
    return [
        {"W": jax.random.normal(k, (m, n)) * jnp.sqrt(2.0 / m), "b": jnp.zeros(n)}
        for k, m, n in zip(keys, sizes[:-1], sizes[1:], strict=True)
    ]


def loss_fn(params, x, y):
    for layer in params[:-1]:
        x = jax.nn.relu(x @ layer["W"] + layer["b"])
    logits = x @ params[-1]["W"] + params[-1]["b"]
    logp = jax.nn.log_softmax(logits)
    return -jnp.take_along_axis(logp, y[:, None], 1).mean()


@jax.jit
def train_step(params, x, y, lr):
    """One SGD step; the parameters are a pytree, so tree_map updates them all."""
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    return jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads), loss


def example_loss(params, x, y):
    """The loss of one example: x of shape (d,), y a scalar label."""
    return loss_fn(params, x[None], y[None])


# per-example losses of a batch, mapped over x and y but not over the parameters
per_example = jax.jit(jax.vmap(example_loss, in_axes=(None, 0, 0)))
