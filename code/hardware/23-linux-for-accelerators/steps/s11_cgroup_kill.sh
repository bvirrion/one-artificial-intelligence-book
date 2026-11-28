# A process that allocates 50 MB at a time, started by systemd as a unit whose cgroup may hold
# at most 200 MB and no swap. What it printed, the end systemd recorded, and the kernel's log.
# needs: systemd-run
systemd-run --user --pipe --wait --collect --unit=oai-hw23-grow \
    -p MemoryMax=200M -p MemorySwapMax=0 \
    "$(command -v python3)" -c '
import sys
chunks = []
for i in range(1, 21):
    chunks.append(bytearray(50 * 10**6))   # zero-filled, so every page is touched
    print(f"holding {50 * i} MB", flush=True)
print("never reached")
' 2>&1 | grep -v -E "^(Service runtime|CPU time|Memory peak|Memory swap peak)"  # these vary
echo "systemd-run exit status: ${PIPESTATUS[0]}"
echo "the kernel's log:"
dmesg | grep -A1 "oom_memcg=.*oai-hw23-grow" | tail -1 \
    | sed -E 's/^\[[ 0-9.]+\] //; s/process [0-9]+ /process /; s/, (UID|pgtables).*//' \
    | tr ',' '\n' | sed 's/^ */  /'
