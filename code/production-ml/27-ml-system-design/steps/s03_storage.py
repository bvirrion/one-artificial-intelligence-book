"""Back-of-the-envelope numbers for an ML system (chapter 27)."""
from envelope import q

ROWS = [  # (what, entities, bytes each)
    ("fraud: features per customer", q(30e6, "customer"), q(200 * 4, "B/customer")),
    ("feed: item embeddings, float32", q(50e6, "item"), q(64 * 4, "B/item")),
    ("feed: item embeddings, int8", q(50e6, "item"), q(64 * 1, "B/item")),
    ("feed: user embeddings, float32", q(20e6, "user"), q(64 * 4, "B/user")),
    ("retrieval: chunk vectors, float32", q(200e3 * 8, "chunk"), q(384 * 4, "B/chunk")),
    ("retrieval: chunk text", q(200e3 * 8, "chunk"), q(2_000, "B/chunk")),
]
for what, count, size in ROWS:
    print(f"{what:36s} {(count * size).to('GB'):8.2f} GB")
logged = q(4630, "req/s") * q(2_000, "B/req") * q(90, "day")  # every feed request
print(f"feed: 90 days of request logs at 2 KB each, at peak rate: "
      f"{logged.to('TB'):.0f} TB")
