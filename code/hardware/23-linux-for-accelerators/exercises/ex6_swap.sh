# s11's process with a 200 MB limit but swap allowed, asked for 400 MB: what it printed, and
# whether systemd recorded a kill.
# needs: systemd-run
systemd-run --user --pipe --wait --collect --unit=oai-hw23-swap -p MemoryMax=200M \
    "$(command -v python3)" -c '
chunks = []
for i in range(1, 9):
    chunks.append(bytearray(50 * 10**6))
    print(f"holding {50 * i} MB", flush=True)
print("done")
' 2>&1 | grep -E "^(holding|done|Finished|Main)"
