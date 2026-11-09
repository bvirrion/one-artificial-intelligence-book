import os

os.sched_setaffinity(0, {0})  # one core for the whole process: the devices below share it
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"  # read when jax starts
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402

print(jax.devices())
print(len(jax.devices()), "devices on", len(os.sched_getaffinity(0)), "core")
