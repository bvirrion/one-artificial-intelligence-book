# needs: iverilog verilator
# Exercise 25.4: the unit with `signed` forgotten: what the linter says, what a test of
# positive bytes says, and what s01's full-range test says.
set -e
work=$(mktemp -d)
verilator --lint-only -Wall -Wno-DECLFILENAME exercises/mac_unsigned.v && echo "lint: clean"
iverilog -g2005 -o "$work/tb" steps/tb_mac.v exercises/mac_unsigned.v
for range in "0 127" "-128 127"; do
    set -- $range
    python steps/vectors.py write --n 1024 --low "$1" --high "$2" --seed 1 --vectors "$work/vectors.hex"
    (cd "$work" && vvp -n tb +N=1024 +L=16 | grep -E '^-?[0-9]+$' > sums.txt)
    echo "bytes from $1 to $2:"
    python steps/vectors.py check --L 16 --vectors "$work/vectors.hex" --sums "$work/sums.txt"
done
rm "$work/vectors.hex" "$work/tb" "$work/sums.txt"
rmdir "$work"
