// A kernel that calls an ordinary C++ function. Without a qualifier, a function is
// __host__ only: compiled for the CPU, not the GPU, so device code cannot call it.
// The fix is to declare it __host__ __device__, which compiles it for both.
float squared(float v) { return v * v; }

__global__ void square_all(int n, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = squared(y[i]);
}
