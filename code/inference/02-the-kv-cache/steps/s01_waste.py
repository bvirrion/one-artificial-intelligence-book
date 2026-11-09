from lab.base_model import BASE


def kv_vectors(prompt, n, layers):
    """Key-and-value pairs one generation of n tokens computes: with no cache, and with one."""
    no_cache = sum(prompt + i for i in range(n)) * layers  # step i rereads all prompt + i tokens
    cached = (prompt + n - 1) * layers  # each token once; the last one is never read
    return no_cache, cached


print("prompt  output  no cache   cached  ratio")
for prompt, n in ((16, 16), (16, 100), (64, 64), (8, 120)):
    a, b = kv_vectors(prompt, n, BASE.layers)
    print(f"{prompt:6d}  {n:6d}  {a:8,d}  {b:7,d}  {a / b:5.1f}")
