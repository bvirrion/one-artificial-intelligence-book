// A matrix add over a 2-D grid: each thread owns one element (row, col) of a rows x cols matrix
// stored row by row. Blocks of 32 x 8 threads, x along the columns so that the 32 lanes of a
// warp read 32 neighbouring floats; the grid rounds both sizes up, and the check covers both.
#include <cstdio>

__global__ void add2d(int rows, int cols, const float* a, const float* b, float* c) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) {
        int k = row * cols + col;
        c[k] = a[k] + b[k];
    }
}

void launch_add2d(int rows, int cols, const float* a, const float* b, float* c) {
    dim3 block(32, 8);
    dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    add2d<<<grid, block>>>(rows, cols, a, b, c);
}
