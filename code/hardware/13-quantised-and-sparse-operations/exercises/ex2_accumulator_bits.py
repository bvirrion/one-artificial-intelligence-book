"""How wide an accumulator must be: the largest sum of K products of two signed b-bit integers
is K (2^(b-1))^2 in magnitude, which needs 2b - 1 + log2 K bits plus a sign. For int8 and int4
operands and dot products of 32 to 1,048,576 terms, and the longest dot product an int16 and an
int32 accumulator can hold without risk. Exact."""
import math

for bits in (8, 4):
    top = 2 ** (bits - 1)                                # -128 * -128 is the largest product
    for k in (32, 4096, 65536, 1048576):
        need = math.ceil(math.log2(k * top * top + 1)) + 1
        print(f"int{bits}, K = {k:9,d}: worst sum {k * top * top:16,d}, needs {need:2d} bits")
    for acc in (16, 32):
        most = (2 ** (acc - 1) - 1) // (top * top)
        print(f"int{bits} into int{acc}: at most {most:,d} worst-case products")
