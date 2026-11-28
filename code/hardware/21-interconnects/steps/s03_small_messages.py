"""The loopback link's bandwidth, measured the way a quick benchmark often does: 64-byte
messages, bytes divided by time. Then with 8 MiB messages. Measured on the laptop."""
from pingpong import tcp

times, _ = tcp([64, 8 * 2**20], lambda n: 200 if n == 64 else 30)
small, large = 64 / times[64], 8 * 2**20 / times[8 * 2**20]
print(f"64-byte messages:  {small / 1e6:8.2f} MB/s")
print(f"8 MiB messages:    {large / 1e6:8.2f} MB/s")
print(f"the small-message figure is {large / small:,.0f} times too low")
