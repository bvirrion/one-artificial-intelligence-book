# The same vectorised s04 at n = 256: three matrices of 256 KiB each, 768 KiB in all, which
# fit in this core's 2 MiB L2 cache. What does blocking buy here?
set -e
DIR=$(mktemp -d)
g++ -std=c++20 -O3 -mavx2 -mfma -o "$DIR/blocked" steps/s04_blocked.cpp
"$DIR/blocked" 256
rm "$DIR/blocked" && rmdir "$DIR"
