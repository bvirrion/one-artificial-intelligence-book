"""Exercise 4: read every gzip member with zlib, and see what one call of zlib.decompress left unread."""
import gzip
import zlib

from lab.crawl import make_mini_crawl

data = make_mini_crawl().read_bytes()
one = zlib.decompressobj(31)
first = one.decompress(data)
print(f"one call: {len(first)} bytes out, {len(data) - len(one.unused_data):,} of {len(data):,} compressed bytes read")
members, at, out = 0, 0, 0
while at < len(data):
    d = zlib.decompressobj(31)
    out += len(d.decompress(data[at:]))
    if not d.eof:
        raise ValueError(f"member {members} cut short at byte {at}")
    members += 1
    at = len(data) - len(d.unused_data)
print(f"a loop of decompressobj: {members} members, {out:,} bytes out, ends at byte {at:,}")
whole = gzip.decompress(data)
print(f"the same records as one gzip member: {len(gzip.compress(whole, mtime=0)):,} bytes")
