# What the machine says about its caches: lscpu's summary, then one core's view from /sys.
lscpu | grep -E "^(Model name|L1d|L2|L3)"
echo "cpu0's caches:"
for d in /sys/devices/system/cpu/cpu0/cache/index*; do
    printf '  L%s %-12s %6s, %2s-way, %s-byte lines, %5s sets\n' \
        "$(cat "$d/level")" "$(cat "$d/type")" "$(cat "$d/size")" \
        "$(cat "$d/ways_of_associativity")" "$(cat "$d/coherency_line_size")" \
        "$(cat "$d/number_of_sets")"
done
