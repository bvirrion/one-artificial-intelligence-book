# s04 compiled again, now allowed to vectorise: -O3 turns on GCC's loop vectoriser and
# -mavx2 -mfma lets it use eight-float AVX2 registers and fused multiply-adds. Run at
# n = 1,024 and 2,048.
set -e
DIR=$(mktemp -d)
g++ -std=c++20 -O3 -mavx2 -mfma -o "$DIR/blocked" steps/s04_blocked.cpp
"$DIR/blocked" 1024
"$DIR/blocked" 2048
rm "$DIR/blocked" && rmdir "$DIR"
