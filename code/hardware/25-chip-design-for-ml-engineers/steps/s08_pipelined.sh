# needs: iverilog verilator
# The pipelined unit: linted, its first six cycles traced on pairs (1, 2), (3, 4), ..., then
# the 1,024 random pairs of s01, its testbench told to wait one more cycle for each result.
set -e
work=$(mktemp -d)
verilator --lint-only -Wall steps/mac_pipe.v && echo "mac_pipe.v: lint clean"
iverilog -g2005 -DPIPE -P tb.LAT=2 -o "$work/tb" steps/tb_mac.v steps/mac_pipe.v
printf '0102\n0304\n0506\n0708\n' > "$work/vectors.hex"
(cd "$work" && vvp -n tb +N=4 +L=4 +TRACE | grep cycle)
python steps/vectors.py write --n 1024 --seed 1 --vectors "$work/vectors.hex"
(cd "$work" && vvp -n tb +N=1024 +L=16 | grep -E '^-?[0-9]+$' > sums.txt)
python steps/vectors.py check --L 16 --vectors "$work/vectors.hex" --sums "$work/sums.txt"
rm "$work/vectors.hex" "$work/tb" "$work/sums.txt"
rmdir "$work"
