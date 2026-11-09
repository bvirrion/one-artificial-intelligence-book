import socket
import time

import torch
from lab.engine_ctl import Engine
from torch import nn

torch.manual_seed(21)
torch.set_num_threads(1)
PORT, TEXT, OUTPUT = 30210, 20, 64  # the worker (router on 30211); tokens of text, of answer


class Encoder(nn.Module):  # the shape of a vision transformer, untrained: for time only
    def __init__(self, patch=16, d=192, blocks=6, heads=3):
        super().__init__()
        self.patch = nn.Conv2d(3, d, kernel_size=patch, stride=patch)  # one vector a patch
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.out = nn.Linear(d, 128)  # into the decoder's width, BASE's 128

    def forward(self, image):  # (batch, 3, H, W) -> (batch, H W / patch^2, 128)
        x = self.patch(image).flatten(2).transpose(1, 2)
        return self.out(self.blocks(x))


def encode_ms(encoder, side, repeats=5):  # the median time to encode one image
    image, times = torch.rand(1, 3, side, side), []
    with torch.no_grad():
        for _ in range(repeats + 1):
            start = time.perf_counter()
            tokens = encoder(image)
            times.append(1000 * (time.perf_counter() - start))
    return tokens.shape[1], sorted(times[1:])[repeats // 2]


def generate(n_prompt, salt=0):  # the engine takes ids, not vectors: positions as ids
    ids = " ".join(str((7 * i + salt) % 512) for i in range(n_prompt))  # salt: another image
    with socket.create_connection(("127.0.0.1", PORT + 1)) as conn:
        start = time.perf_counter()
        conn.sendall(f"0 {OUTPUT} {ids}\n".encode())
        lines = conn.makefile()
        first = lines.readline()
        ttft = 1000 * (time.perf_counter() - start)
        rest = list(lines)
        decode = 1000 * (time.perf_counter() - start) - ttft
        return ttft, decode, (rest or [first])[-1].split()[0]


if __name__ == "__main__":
    encoder = Encoder().eval()
    print("image      tokens  encoder (ms)  prefill (ms)  decode 64 (ms)  encoder share")
    with Engine(tier="latency", block_size=2048, port=PORT):
        for side in (224, 448, 672, 896):
            n, enc = encode_ms(encoder, side)
            prefill, decode, end = generate(n + TEXT)
            if end != "end":
                print(f"{side:4} px {n:9,}  {enc:12.1f}  the engine answered: {end}")
                continue
            total = enc + prefill + decode
            print(f"{side:4} px {n:9,}  {enc:12.1f}  {prefill:12.1f}  {decode:14.1f}"
                  f"  {enc / total:13.0%}")
