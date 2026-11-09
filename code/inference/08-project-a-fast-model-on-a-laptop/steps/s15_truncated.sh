# A copy cut short, as an interrupted download leaves it: read with the check, then by a reader without it.
set -e
ENGINE=../../../.lab-cache/engine
head -c 2000000 "$ENGINE/base.oaiw" > "$ENGINE/truncated.oaiw"
g++ -std=c++20 -O2 -o "$ENGINE/forward" steps/s08_forward.cpp
"$ENGINE/forward" "$ENGINE/truncated.oaiw" || echo "exit status $?"
python -c "from lab.export import read_header; read_header('$ENGINE/truncated.oaiw')" 2>&1 | tail -1
echo "without the check on fread's count:"
sed 's/if (std::fread(out, 1, n, file) != n) throw/std::fread(out, 1, n, file); if (false) throw/' \
    steps/s08_forward.cpp > "$ENGINE/unchecked.cpp"
sed -i 's/if (longer) throw/if (false) throw/' "$ENGINE/unchecked.cpp"
LC_ALL=C g++ -std=c++20 -O2 -o "$ENGINE/unchecked" "$ENGINE/unchecked.cpp"  # plain quotes in the warning
"$ENGINE/unchecked" "$ENGINE/truncated.oaiw"
