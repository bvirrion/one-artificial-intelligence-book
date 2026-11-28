# STREAM's triad over 256 MiB arrays, compiled twice: at -O2, which GCC 11 does not vectorise,
# and at -O3 -mavx2 as in s02. Three runs of each, alternated.
set -e
DIR=$(mktemp -d)
STEP="$(dirname "$0")/../steps/s02_stream.sh"
sed -n "/^cat > /,/^CPP$/p" "$STEP" | sed '1d;$d' > "$DIR/stream.cpp"
g++ -std=c++20 -O2 -o "$DIR/scalar" "$DIR/stream.cpp"
g++ -std=c++20 -O3 -mavx2 -o "$DIR/vector" "$DIR/stream.cpp"
for run in 1 2 3; do
    echo "run $run  -O2:         $("$DIR/scalar" | grep triad)"
    echo "run $run  -O3 -mavx2:  $("$DIR/vector" | grep triad)"
done
rm "$DIR/stream.cpp" "$DIR/scalar" "$DIR/vector" && rmdir "$DIR"
