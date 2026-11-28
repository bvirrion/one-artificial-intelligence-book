# needs: iverilog
# The same unit with a 16-bit accumulator: first the quick test a busy engineer writes, small
# values in short dot products; then the full byte range in dot products of 64.
set -e
work=$(mktemp -d)
iverilog -g2005 -P tb.ACC=16 -o "$work/tb" steps/tb_mac.v steps/mac.v
run() {  # low high L
    python steps/vectors.py write --n 1024 --low "$1" --high "$2" --seed 2 \
        --vectors "$work/vectors.hex"
    (cd "$work" && vvp -n tb +N=1024 +L="$3" | grep -E '^-?[0-9]+$' > sums.txt)
    echo "bytes from $1 to $2:"
    python steps/vectors.py check --L "$3" --vectors "$work/vectors.hex" --sums "$work/sums.txt"
}
run -7 7 16
run -128 127 64
rm "$work/vectors.hex" "$work/tb" "$work/sums.txt"
rmdir "$work"
