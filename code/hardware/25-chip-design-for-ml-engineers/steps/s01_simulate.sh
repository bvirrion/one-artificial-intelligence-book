# needs: iverilog
# The MAC against Python on 1,024 random pairs of signed bytes, as 64 dot products of 16:
# write the vectors, compile the unit and its testbench with Icarus Verilog, run, compare.
set -e
work=$(mktemp -d)
python steps/vectors.py write --n 1024 --seed 1 --vectors "$work/vectors.hex"
iverilog -g2005 -o "$work/tb" steps/tb_mac.v steps/mac.v
(cd "$work" && vvp -n tb +N=1024 +L=16 | grep -E '^-?[0-9]+$' > sums.txt)
python steps/vectors.py check --L 16 --vectors "$work/vectors.hex" --sums "$work/sums.txt"
rm "$work/vectors.hex" "$work/tb" "$work/sums.txt"
rmdir "$work"
