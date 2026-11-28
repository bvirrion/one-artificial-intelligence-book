// The transfers of s02 made asynchronous: page-locked host buffers (cudaMallocHost), a stream,
// copies and the kernel queued on it with cudaMemcpyAsync, and one wait at the end. The host
// thread returns from each call at once; the stream runs them in the order they were queued.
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
    if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
    const int n = 1 << 20;
    const size_t bytes = n * sizeof(float);
    float *hx, *hy, *dx, *dy;
    CHECK(cudaMallocHost(&hx, bytes));  // page-locked: the device can copy it by DMA
    CHECK(cudaMallocHost(&hy, bytes));
    for (int i = 0; i < n; i++) { hx[i] = 1.0f; hy[i] = 2.0f; }
    CHECK(cudaMalloc(&dx, bytes));
    CHECK(cudaMalloc(&dy, bytes));

    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));
    CHECK(cudaMemcpyAsync(dx, hx, bytes, cudaMemcpyHostToDevice, s));
    CHECK(cudaMemcpyAsync(dy, hy, bytes, cudaMemcpyHostToDevice, s));
    saxpy<<<(n + 255) / 256, 256, 0, s>>>(n, 3.0f, dx, dy);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(hy, dy, bytes, cudaMemcpyDeviceToHost, s));
    // the host is free here: four operations are queued and none has had to finish
    CHECK(cudaStreamSynchronize(s));    // the synchronisation point: hy is ready after it
    std::printf("y[0] = %.1f\n", hy[0]);

    CHECK(cudaStreamDestroy(s));
    CHECK(cudaFree(dx));
    CHECK(cudaFree(dy));
    CHECK(cudaFreeHost(hx));
    CHECK(cudaFreeHost(hy));
    return 0;
}
