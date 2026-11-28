# needs: iverilog
# Exercise 25.3: the 16-bit accumulator on full-range bytes, at dot products of 4 to 64 pairs:
# how many of 1,024 pairs' dot products come out right at each length.
set -e
work=$(mktemp -d)
iverilog -g2005 -P tb.ACC=16 -o "$work/tb" steps/tb_mac.v steps/mac.v
python steps/vectors.py write --n 1024 --seed 3 --vectors "$work/vectors.hex"
for L in 4 8 16 32 64; do
    (cd "$work" && vvp -n tb +N=1024 +L=$L | grep -E '^-?[0-9]+$' > sums.txt)
    python steps/vectors.py check --L $L --vectors "$work/vectors.hex" --sums "$work/sums.txt" | head -1
done
rm "$work/vectors.hex" "$work/tb" "$work/sums.txt"
rmdir "$work"
