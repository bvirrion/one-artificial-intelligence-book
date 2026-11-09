# The same file as the previous step, built three ways; only the first line of output changes.
set -e
BIN=$(mktemp -d)
trap 'rm -f "$BIN/int8"; rmdir "$BIN"' EXIT
for FLAGS in "-O2" "-O3 -march=native" "-O3 -march=native -ffast-math"; do
    g++ -std=c++20 $FLAGS -Wall -Wextra -o "$BIN/int8" steps/s12_cpp_int8.cpp
    echo "$FLAGS: $("$BIN/int8" | head -n 1)"
done
