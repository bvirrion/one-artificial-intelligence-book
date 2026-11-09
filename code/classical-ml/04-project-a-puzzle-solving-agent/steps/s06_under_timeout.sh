ulimit -v 1500000
timeout 5 python steps/fifteen_swapped.py 2>&1 | tail -1
echo "exit codes (timeout, tail): ${PIPESTATUS[0]} ${PIPESTATUS[1]}"
