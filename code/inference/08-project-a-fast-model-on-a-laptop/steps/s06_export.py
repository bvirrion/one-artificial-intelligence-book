from lab.base_model import base_model
from lab.export import export_weights, link, order, read_header

model, tok = base_model()
path = link(export_weights(model), "base.oaiw")  # .lab-cache/engine/base.oaiw, a fixed name for the C++ and Rust
data = path.read_bytes()
print(f"{path.name} -> {path.resolve().name}, {len(data):,} bytes")
print("header:", read_header(path))
print("first 30 bytes:", data[:30].hex(" "))
state, spans, at = model.state_dict(), {}, 30
for name in order(model.cfg):
    spans[name] = (at, at + 4 * state[name].numel())
    at = spans[name][1]
for name in order(model.cfg)[:4] + ["...", "head.weight"]:
    print(f"{name:24} {tuple(state[name].shape)!s:11} bytes {spans[name][0]:9,} to {spans[name][1]:9,}"
          if name in spans else name)
print(f"{'sha256 digest':36} bytes {at:9,} to {len(data):9,}")
