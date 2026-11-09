import zlib

from lab.crawl import iter_warc, make_mini_crawl

path = make_mini_crawl()
records = iter_warc(path)
info = next(records)
print(f"== record 0, a {info.warc['WARC-Type']} record: what the file is")
print(info.body.decode().strip())
page = next(records)
print("== record 1, layer 1: the WARC headers, written by the crawler")
for name, value in page.warc.items():
    print(f"  {name}: {value}")
print("== layer 2: the HTTP reply, written by the server")
print(f"  status {page.status}")
for name, value in page.http.items():
    print(f"  {name}: {value}")
print("== layer 3: the page, written by the site")
html = page.body.decode("utf8")
print(f"  {len(page.body)} bytes, starting {html[:72]!r}")
start = html.index("<p>")
print(f"  the first paragraph: {html[start : start + 64]!r}")
print("== how many records?")
data = zlib.decompress(path.read_bytes(), 31)  # 31: a gzip header, then deflate
print(f"  {len(data):,} bytes of records, {data.count(b'WARC/1.0')} record(s)")
