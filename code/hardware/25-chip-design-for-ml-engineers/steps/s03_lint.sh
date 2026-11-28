# needs: verilator
# Verilator's linter, every warning on, over the unit and over a copy with two mistakes that
# Icarus compiles and simulates without a word; lines folded at 86 characters.
for unit in mac mac_bad; do
    echo "== $unit.v"
    verilator --lint-only -Wall "steps/$unit.v" 2>&1 | sed "s/ *$//" | fold -s -w 86
    echo "exit status ${PIPESTATUS[0]}"
done
