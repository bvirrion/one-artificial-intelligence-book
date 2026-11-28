# needs: nvcc
# The toolkit this book compiles with, and what this machine lacks: a GPU to run on.
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
"$NVCC" --version | tail -n 2
if command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1; then
    echo "a GPU is visible"
else
    echo "no GPU visible: every .cu file in this book is compiled, never run"
fi
