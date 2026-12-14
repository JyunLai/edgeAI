#pragma once
// =============================================================================
//  smem.cuh  --  Kernel 3: shared-memory tiling, one output per thread (Part 3a)
// =============================================================================
//  Row-major, FP32:  C (MxN) = alpha * A (MxK) @ B (KxN) + beta * C
//  YOU EDIT THIS FILE.
// =============================================================================
#include "../common.cuh"

// Each block computes a TILE x TILE tile of C. Loop over K in steps of TILE:
// cooperatively load a tile of A and a tile of B into __shared__ memory,
// __syncthreads(), accumulate, __syncthreads().
// Must handle ANY M, N, K (zero-pad out-of-range tile elements).
template <int TILE>
__global__ void sgemm_smem(int M, int N, int K, float alpha,
                           const float* __restrict__ A,
                           const float* __restrict__ B, float beta,
                           float* __restrict__ C) {
  // TODO(Part 3a)
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  int col = blockIdx.x * TILE + threadIdx.x;
  int row = blockIdx.y * TILE + threadIdx.y;

  float acc = 0.0f;

  for (int kStep = 0; kStep < K; kStep += TILE) {
    if (row < M && (kStep + threadIdx.x) < K) {
      As[threadIdx.y][threadIdx.x] = A[row * (size_t)K + kStep + threadIdx.x];
    }
    else {
      As[threadIdx.y][threadIdx.x] = 0.0f;
    }

    if ((kStep + threadIdx.y) < K && col < N) {
      Bs[threadIdx.y][threadIdx.x] = B[(kStep + threadIdx.y) * (size_t)N + col];
    }
    else {
      Bs[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];

    __syncthreads();
  }

  if (row < M && col < N) {
    if (beta == 0.0f) {
      C[row * (size_t)N + col] = alpha * acc;
    }
    else {
      C[row * (size_t)N + col] = alpha * acc + beta * C[row * (size_t)N + col];
    }
  }
}

template <int TILE>
bool launch_smem(int M, int N, int K, float alpha, const float* A,
                 const float* B, float beta, float* C, cudaStream_t s) {
  // TODO(Part 3a)
  dim3 block(TILE, TILE);

  dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

  sgemm_smem<TILE><<<grid, block, 0, s>>>(M, N, K, alpha, A, B, beta, C);

  return true;
}
