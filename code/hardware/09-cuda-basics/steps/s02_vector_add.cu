// The first CUDA kernel: y = a x + y over n floats, one element a thread, with the host code
// that allocates device memory, copies the inputs over, launches 4,096 blocks of 256 threads,
// waits, and copies the result back. Every CUDA call returns an error code; CHECK reads each.
#include <cstdio>
#include <cstdlib>

#define CHECK(call)                                                          \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,          \
                         cudaGetErrorString(err));                           \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

__global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

int main() {
    const int n = 1 << 20;
    const size_t bytes = n * sizeof(float);
    float* hx = (float*)std::malloc(bytes);
    float* hy = (float*)std::malloc(bytes);
    for (int i = 0; i < n; i++) { hx[i] = 1.0f; hy[i] = 2.0f; }

    float *dx, *dy;
    CHECK(cudaMalloc(&dx, bytes));
    CHECK(cudaMalloc(&dy, bytes));
    CHECK(cudaMemcpy(dx, hx, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dy, hy, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    saxpy<<<blocks, threads>>>(n, 3.0f, dx, dy);
    CHECK(cudaGetLastError());          // a bad launch configuration is reported here
    CHECK(cudaDeviceSynchronize());     // an error inside the kernel is reported here

    CHECK(cudaMemcpy(hy, dy, bytes, cudaMemcpyDeviceToHost));
    std::printf("y[0] = %.1f, y[n-1] = %.1f\n", hy[0], hy[n - 1]);
    CHECK(cudaFree(dx));
    CHECK(cudaFree(dy));
    std::free(hx);
    std::free(hy);
    return 0;
}
