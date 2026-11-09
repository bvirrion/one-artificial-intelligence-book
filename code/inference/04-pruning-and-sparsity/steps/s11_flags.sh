# The file of the previous step, built with the flags that let g++ vectorise the dense loop.
set -e
BIN=$(mktemp -d)
trap 'rm -f "$BIN/csr"; rmdir "$BIN"' EXIT
g++ -std=c++20 -O3 -march=native -ffast-math -Wall -Wextra -o "$BIN/csr" steps/s10_csr.cpp
"$BIN/csr"
