"""Worked design: a home feed (chapter 27)."""
from envelope import q

peak = q(20e6, "user") * q(8, "req/user") / q(1, "day") * 2.5
candidates = q(4 * 500, "cand/req")  # four sources, 500 candidates each
rank_cpu = q(20, "us/cand")  # a gradient-boosted ranker, one CPU core
per_request = candidates * rank_cpu
cores = (peak * per_request).to("") * 1.3  # 30 % headroom
ms = per_request.to("ms/req")
print(f"peak {peak.to('req/s'):.0f} req/s; ranking {ms:.0f} ms of CPU a request; "
      f"{cores:.0f} cores at peak with 30 % headroom")
print(f"one request ranked on one core: {ms:.0f} ms of the ranker's 40 ms; split over "
      f"4 cores: {ms / 4:.0f} ms")
index = q(50e6, "item") * q(64, "B/item")  # int8 item vectors
print(f"candidate index: {index.to('GB'):.1f} GB of int8 vectors, one copy per replica")
log = peak * q(2_000, "B/req") * q(1, "day")
print(f"impression log at peak rate: {log.to('GB'):,.0f} GB a day")
