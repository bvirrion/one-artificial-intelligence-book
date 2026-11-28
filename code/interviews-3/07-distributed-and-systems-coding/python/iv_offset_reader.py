import struct
import zlib

MAX_RECORD = 1 << 24  # a longer length can only be damage


def read_from(path, offset):
    """Yield (payload, offset just after it) for the frames of iv_crc_frames,
    from a byte offset a previous run saved: the offset is the whole state.
    A frame still being written at the end is left for the next call."""
    with open(path, "rb") as f:
        f.seek(offset)
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            n, crc = struct.unpack("<II", head[4:])
            if head[:4] != b"REC1" or n > MAX_RECORD:  # before trusting the length
                raise ValueError(f"damaged header at byte {offset}")
            payload = f.read(n)
            if len(payload) < n:
                return  # the writer has not finished this one
            if zlib.crc32(payload) != crc:
                raise ValueError(f"damaged frame at byte {offset}")
            offset += 12 + n
            yield payload, offset
