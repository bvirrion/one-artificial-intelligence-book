# needs: iverilog
# What s01's random test reached, and a directed test for the corner it never reached:
# 131,073 products of -128 by -128 in one dot product: 2^31 + 2^14, past 2^31 - 1.
set -e
work=$(mktemp -d)
python steps/vectors.py write --n 1024 --seed 1 --vectors "$work/vectors.hex"
echo "s01's random pairs:"
python steps/vectors.py cover --L 16 --vectors "$work/vectors.hex"
python steps/vectors.py write --n 131073 --low -128 --high -128 --vectors "$work/vectors.hex"
iverilog -g2005 -o "$work/tb" steps/tb_mac.v steps/mac.v
(cd "$work" && vvp -n tb +N=131073 +L=131073 | grep -E '^-?[0-9]+$' > sums.txt)
echo "the directed test:"
python steps/vectors.py cover --L 131073 --vectors "$work/vectors.hex"
python steps/vectors.py check --L 131073 --vectors "$work/vectors.hex" --sums "$work/sums.txt"
rm "$work/vectors.hex" "$work/tb" "$work/sums.txt"
rmdir "$work"
