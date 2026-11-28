# needs: nvcc
# s02's kernel as nvcc lowers it: the PTX (a virtual instruction set, kept in the binary so that
# newer GPUs can compile it again) and the SASS (the real instructions for sm_80).
set -e
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
BIN=$(dirname "$NVCC")
DIR=$(mktemp -d)
"$NVCC" -arch=sm_80 -O2 -ptx -o "$DIR/k.ptx" steps/s02_vector_add.cu
echo "== PTX of saxpy (body)"
sed -n '/^.visible .entry _Z5saxpy/,/^}/p' "$DIR/k.ptx" | sed -n '/^{/,/^}/p' \
    | grep -v '^\s*$' | expand -t 4
"$NVCC" -arch=sm_80 -O2 -c -o "$DIR/k.o" steps/s02_vector_add.cu
echo "== SASS of saxpy"
"$BIN/cuobjdump" -sass -fun _Z5saxpyifPKfPf "$DIR/k.o" | grep -E '^\s+/\*[0-9a-f]{4}\*/' \
    | sed -E 's#^\s+/\*([0-9a-f]{4})\*/\s+#\1  #; s#\s*/\* 0x[0-9a-f]+ \*/##; s#\s+;#;#' \
    | grep -v NOP
rm "$DIR/k.ptx" "$DIR/k.o"
rmdir "$DIR"
