import tempfile

from lab.objectstore import LocalObjectStore

print("lab.objectstore: a stand-in over a local directory, not a remote store")
with tempfile.TemporaryDirectory() as root:
    store = LocalObjectStore(root)
    for rank in range(4):
        store.put(f"ckpt/100/r{rank}", bytes([rank]) * 1000)
    store.put("ckpt/100", b"not a directory: a key like any other")
    print("keys under ckpt/100/:", store.list("ckpt/100/"))
    print("keys under ckpt/1   :", store.list("ckpt/1"))
    store.put("ckpt/100/r0", b"new")
    print("get after a replacing put:", store.get("ckpt/100/r0"))
    print("bytes 10 to 14 of r2     :", store.get("ckpt/100/r2", 10, 14))
    print("requests:", store.stats)
