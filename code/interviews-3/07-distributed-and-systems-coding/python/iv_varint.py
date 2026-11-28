def encode(n):
    """Unsigned LEB128: 7 bits per byte, low bits first, high bit = more."""
    out = bytearray()
    while True:
        low, n = n & 0x7F, n >> 7
        out.append(low | (0x80 if n else 0))
        if not n:
            return bytes(out)


def decode(buf, pos=0):
    """(value, next position) of the varint at pos. Raises ValueError if it is
    cut short, overlong (a last byte of zero), over 10 bytes or over 64 bits."""
    value = 0
    for i in range(10):
        if pos + i >= len(buf):
            raise ValueError("truncated")
        b = buf[pos + i]
        value |= (b & 0x7F) << (7 * i)
        if not b & 0x80:
            if i and b == 0:
                raise ValueError("overlong")
            if value >> 64:
                raise ValueError("above 64 bits")
            return value, pos + i + 1
    raise ValueError("more than 10 bytes")
