import struct
import zlib

MAGIC = b"REC1"


def frame(payload):
    """MAGIC, a little-endian u32 length and CRC-32, then the payload."""
    return MAGIC + struct.pack("<II", len(payload), zlib.crc32(payload)) + payload


def records(buf):
    """Every intact record of buf. A damaged one is skipped by searching for
    the next MAGIC, so one bad byte costs one record, not the rest of the file."""
    out, pos = [], buf.find(MAGIC)
    while pos != -1:
        body = pos + 12
        if body <= len(buf):
            n, crc = struct.unpack_from("<II", buf, pos + 4)
            payload = buf[body:body + n]
            if len(payload) == n and zlib.crc32(payload) == crc:
                out.append(payload)
                pos = buf.find(MAGIC, body + n)
                continue
        pos = buf.find(MAGIC, pos + 1)  # resynchronise one byte further on
    return out
