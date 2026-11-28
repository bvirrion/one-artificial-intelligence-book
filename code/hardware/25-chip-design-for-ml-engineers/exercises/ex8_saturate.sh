# needs: iverilog
# Exercise 25.8: the saturating accumulator on s01's random test and on s09's directed test.
set -e
work=$(mktemp -d)
iverilog -g2005 -o "$work/tb" steps/tb_mac.v exercises/mac_sat.v
for test in "1024 16 -128 127" "131073 131073 -128 -128"; do
    set -- $test
    python steps/vectors.py write --n "$1" --low "$3" --high "$4" --seed 1 --vectors "$work/vectors.hex"
    (cd "$work" && vvp -n tb +N="$1" +L="$2" | grep -E '^-?[0-9]+$' > sums.txt)
    python steps/vectors.py check --L "$2" --vectors "$work/vectors.hex" --sums "$work/sums.txt"
done
rm "$work/vectors.hex" "$work/tb" "$work/sums.txt"
rmdir "$work"
