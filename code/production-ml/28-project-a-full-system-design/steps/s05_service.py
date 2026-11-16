"""Stage 4: the substitute endpoint on lab.shopservice's server, its latency measured on
this laptop, and a new item that has no vector (chapter 28)."""
import json
import time
from http.server import BaseHTTPRequestHandler

import numpy as np
import subshop as shop
from lab.shopservice import post, serve


class Substitutes:
    def __init__(self, ranker, fallback=True):
        self.ranker, self.fallback = ranker, fallback

    def offer(self, user, item, day):
        if self.fallback and not shop.KNOWN[item]:  # a new item: today's rule
            return {"items": shop.old_rule([item], [day])[0].tolist(), "source": "rule"}
        cands = shop.candidates([item], [day])
        best = shop.rank(self.ranker, [user], [item], cands)[0]
        return {"items": best.tolist(), "source": "ranker"}

    def handler(self):
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                try:
                    body = service.offer(req["user"], req["item"], req["day"])
                    code = 200
                except KeyError as error:
                    code, body = 500, {"error": f"KeyError: {error}"}
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler


ranker = shop.train_ranker()
users, wanted, day = shop.events(2_000, shop.CUT, 120, seed=12)
service = Substitutes(ranker)
server = serve(service, 0)  # port 0: any free port (chapter 6)
url = f"http://127.0.0.1:{server.server_port}/substitute"
for fallback in (False, True):
    service.fallback, codes, ms = fallback, [], []
    for u, w, d in zip(users.tolist(), wanted.tolist(), day.tolist(), strict=True):
        start = time.perf_counter()
        code, body = post(url, {"user": u, "item": w, "day": d})
        ms.append(1000 * (time.perf_counter() - start))
        codes.append(code)
    codes, ms = np.array(codes), np.array(ms)
    print(f"fallback {str(fallback):5s}: {np.sum(codes == 500)} of {len(codes):,} "
          f"answered 500, {np.sum(~shop.KNOWN[wanted])} new items; p50 "
          f"{np.median(ms):.2f} ms, p99 {np.quantile(ms, 0.99):.2f} ms over HTTP")
server.shutdown()
inside = []
for u, w, d in zip(users[:500].tolist(), wanted[:500].tolist(), day[:500].tolist(),
                   strict=True):
    start = time.perf_counter()
    service.offer(u, w, d)
    inside.append(1000 * (time.perf_counter() - start))
print(f"service time inside the process: mean {np.mean(inside):.2f} ms, p99 "
      f"{np.quantile(inside, 0.99):.2f} ms (the design assumed 4.0 ms)")
