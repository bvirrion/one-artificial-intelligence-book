"""Global-memory traffic of one head's forward pass, counted in elements: standard attention
(s01) against FlashAttention's Algorithm 1 (s04), whose tile sizes follow from the on-chip
memory M, in elements: bc = ceil(M / 4d), br = min(bc, d). K and V are read once; Q is read,
and O, ell and m read and written, once for each of the T / bc tiles of K. Never timed."""
from math import ceil

from s01_standard import standard_traffic


def flash_tiles(d, M):
    bc = ceil(M / (4 * d))
    return min(bc, d), bc


def flash_traffic(T, d, M):
    br, bc = flash_tiles(d, M)
    passes = ceil(T / bc)
    return 2 * T * d + passes * (3 * T * d + 4 * T)       # K, V once; Q, O in, O out, ell, m


if __name__ == "__main__":
    d, M = 64, 96 * 1024 // 2                     # 96 KiB of on-chip memory, 2 bytes an element
    br, bc = flash_tiles(d, M)
    print(f"d = {d}, M = {M} elements: tiles br x bc = {br} x {bc}")
    for T in (512, 1024, 2048, 4096, 8192, 16384):
        std, fl = sum(standard_traffic(T, d)), flash_traffic(T, d, M)
        print(f"T {T:5d}: standard {2 * std / 2**20:8.1f} MiB, flash {2 * fl / 2**20:7.1f} MiB,"
              f" ratio {std / fl:4.1f}")
    T = 4096
    for kib in (24, 48, 96, 192):
        M = kib * 1024 // 2
        ratio = sum(standard_traffic(T, d)) / flash_traffic(T, d, M)
        print(f"T 4096, M = {kib:3d} KiB: tiles {flash_tiles(d, M)}, ratio {ratio:4.1f}")
