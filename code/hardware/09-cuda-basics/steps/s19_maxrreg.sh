# needs: nvcc
# s18's kernel compiled twice: as ptxas likes it, and capped at 32 registers a thread with
# -maxrregcount. Then the occupancy each register count allows at 256 threads a block, from
# the compute capability 8.0 limits (lab.gpusim.occupancy): fewer registers, more warps, spills.
set -e
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
DIR=$(mktemp -d)
for cap in "" "-maxrregcount=32"; do
    echo "== nvcc ${cap:-without a cap}"
    "$NVCC" -arch=sm_80 -O2 --resource-usage $cap -c -o "$DIR/k.o" steps/s18_spill.cu 2>&1 \
        | grep -E "spill|Used" \
        | sed -E 's/^ +//; s/ptxas info +: //; s/, [0-9]+ bytes cmem\[0\]//'
done
rm "$DIR/k.o"
rmdir "$DIR"
python - <<'PY'
from lab.gpusim import CC80, occupancy
for regs in (70, 32):
    o = occupancy(CC80, 256, regs, 0)
    print(f"{regs} registers: {o['blocks_per_sm']} blocks, {o['warps_per_sm']} warps per SM,"
          f" occupancy {o['occupancy']:.1%} (limited by {o['limiter']})")
PY
