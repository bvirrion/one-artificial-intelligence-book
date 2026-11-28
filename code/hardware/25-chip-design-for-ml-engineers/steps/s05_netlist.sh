# needs: iverilog
# The generated multipliers of 8 and 16 bits as gate-level Verilog, 320 and 1,408 instances
# of and, or and xor, simulated by Icarus against Verilog's own multiplication.
set -e
work=$(mktemp -d)
for w in 8 16; do
    python steps/arraymult.py $w > "$work/mult.v"
    echo "mult.v: $(grep -c '^    \(and\|or\|xor\) ' "$work/mult.v") gates"
    iverilog -g2005 -P tb.W=$w -o "$work/tb" steps/tb_mult.v "$work/mult.v"
    vvp -n "$work/tb" | grep wrong
done
rm "$work/mult.v" "$work/tb"
rmdir "$work"
