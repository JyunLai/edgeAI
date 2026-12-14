#pragma once

#include "../common.cuh"
#include <stdint.h>

template <int BM, int BN, int TM, int TN>
__device__ __forceinline__ void custom_store_c_float4(
    int N, float alpha, float beta, float* __restrict__ C,
    int tr, int tc, const float* acc) {
  for (int i = 0; i < TM; ++i) {
    const size_t globalRow = (size_t)blockIdx.y * BM + tr * TM + i;
    const size_t globalColBase = (size_t)blockIdx.x * BN + tc * TN;

    #pragma unroll
    for (int j = 0; j < TN; j += 4) {
      const size_t idx = globalRow * (size_t)N + globalColBase + j;
      float4 out;
      const size_t aidx = (size_t)i * TN + j;

      if (beta == 0.0f) {
        out.x = alpha * acc[aidx + 0];
        out.y = alpha * acc[aidx + 1];
        out.z = alpha * acc[aidx + 2];
        out.w = alpha * acc[aidx + 3];
      } else {
        const float4 old = *reinterpret_cast<const float4*>(C + idx);
        out.x = alpha * acc[aidx + 0] + beta * old.x;
        out.y = alpha * acc[aidx + 1] + beta * old.y;
        out.z = alpha * acc[aidx + 2] + beta * old.z;
        out.w = alpha * acc[aidx + 3] + beta * old.w;
      }
      *reinterpret_cast<float4*>(C + idx) = out;
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
sgemm_custom_padding_safe(int M, int N, int K, float alpha,
                          const float* __restrict__ A,
                          const float* __restrict__ B, float beta,
                          float* __restrict__ C) {
  static_assert(BM % TM == 0 && BN % TN == 0,
                "TM and TN must divide BM and BN");

  constexpr int NT = (BM / TM) * (BN / TN);
  __shared__ float As[BK][BM + 4];
  __shared__ float Bs[BK][BN + 4];

  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN);
  const int tc = tid % (BN / TN);

  float acc[TM][TN] = {};
  float ra[TM], rb[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int x = tid; x < BM * BK; x += NT) {
      const int r = x / BK;
      const int c = x % BK;
      const size_t globalRow = (size_t)blockIdx.y * BM + r;
      const size_t globalCol = (size_t)k0 + c;

      if (globalRow < (size_t)M && globalCol < (size_t)K) {
        As[c][r] = A[globalRow * (size_t)K + globalCol];
      } else {
        As[c][r] = 0.0f;
      }
    }

    for (int x = tid; x < BK * BN; x += NT) {
      const int r = x / BN;
      const int c = x % BN;
      const size_t globalRow = (size_t)k0 + r;
      const size_t globalCol = (size_t)blockIdx.x * BN + c;

      if (globalRow < (size_t)K && globalCol < (size_t)N) {
        Bs[r][c] = B[globalRow * (size_t)N + globalCol];
      } else {
        Bs[r][c] = 0.0f;
      }
    }

    __syncthreads();

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        ra[i] = As[k][tr * TM + i];
      #pragma unroll
      for (int j = 0; j < TN; ++j)
        rb[j] = Bs[k][tc * TN + j];

      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] += ra[i] * rb[j];
      }
    }
    __syncthreads();
  }

  for (int i = 0; i < TM; ++i) {
    const size_t globalRow = (size_t)blockIdx.y * BM + tr * TM + i;
    for (int j = 0; j < TN; ++j) {
      const size_t globalCol = (size_t)blockIdx.x * BN + tc * TN + j;
      if (globalRow < (size_t)M && globalCol < (size_t)N) {
        const size_t idx = globalRow * (size_t)N + globalCol;
        if (beta == 0.0f)
          C[idx] = alpha * acc[i][j];
        else
          C[idx] = alpha * acc[i][j] + beta * C[idx];
      }
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
bool launch_custom_padding_safe(int M, int N, int K, float alpha,
                                const float* A, const float* B, float beta,
                                float* C, cudaStream_t s) {
  static_assert(BM % TM == 0 && BN % TN == 0,
                "TM and TN must divide BM and BN");
  constexpr int kThreads = (BM / TM) * (BN / TN);
  static_assert(kThreads <= 1024, "too many threads per block");

  if (M <= 0 || N <= 0 || K < 0) return false;

  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  sgemm_custom_padding_safe<BM, BN, BK, TM, TN>
      <<<grid, kThreads, 0, s>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

template <int BM, int BN, int BK>
__device__ __forceinline__ void custom_load_tile_float4(
    const float* __restrict__ A, const float* __restrict__ B,
    float* sharedA, float* sharedB, int K, int N, int k0, int tid,
    int numThreads) {
  constexpr int AVecsPerRow = BK / 4;
  constexpr int BVecsPerRow = BN / 4;

  #pragma unroll 1
  for (int v = tid; v < BM * AVecsPerRow; v += numThreads) {
    const int r = v / AVecsPerRow;
    const int c = (v % AVecsPerRow) * 4;
    const size_t globalRow = (size_t)blockIdx.y * BM + r;
    const size_t globalCol = (size_t)k0 + c;
    const size_t idx = globalRow * (size_t)K + globalCol;
    const float4 value = *reinterpret_cast<const float4*>(A + idx);
    *reinterpret_cast<float4*>(sharedA + (size_t)r * BK + c) = value;
  }

  #pragma unroll 1
  for (int v = tid; v < BK * BVecsPerRow; v += numThreads) {
    const int r = v / BVecsPerRow;
    const int c = (v % BVecsPerRow) * 4;
    const size_t globalRow = (size_t)k0 + r;
    const size_t globalCol = (size_t)blockIdx.x * BN + c;
    const size_t idx = globalRow * (size_t)N + globalCol;
    const float4 value = *reinterpret_cast<const float4*>(B + idx);
    *reinterpret_cast<float4*>(sharedB + (size_t)r * BN + c) = value;
  }
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
sgemm_custom_fast(int M, int N, int K, float alpha,
                  const float* __restrict__ A,
                  const float* __restrict__ B, float beta,
                  float* __restrict__ C) {
  static_assert(BM % TM == 0 && BN % TN == 0,
                "TM and TN must divide BM and BN");
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TN % 4 == 0,
                "float4 path requires BK, BN and TN divisible by 4");

  constexpr int NT = (BM / TM) * (BN / TN);
  __shared__ __align__(16) float As[BM][BK];
  __shared__ __align__(16) float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN);
  const int tc = tid % (BN / TN);
  float acc[TM][TN] = {};
  float ra[TM], rb[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    custom_load_tile_float4<BM, BN, BK>(
        A, B, &As[0][0], &Bs[0][0], K, N, k0, tid, NT);
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        ra[i] = As[tr * TM + i][k];
      #pragma unroll
      for (int j = 0; j < TN; ++j)
        rb[j] = Bs[k][tc * TN + j];

      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] += ra[i] * rb[j];
      }
    }
    __syncthreads();
  }

  custom_store_c_float4<BM, BN, TM, TN>(
      N, alpha, beta, C, tr, tc, &acc[0][0]);
}

template <int BM, int BN, int BK, int TM, int TN>
bool launch_custom_fast(int M, int N, int K, float alpha,
                        const float* A, const float* B, float beta,
                        float* C, cudaStream_t s) {
  static_assert(BM % TM == 0 && BN % TN == 0,
                "TM and TN must divide BM and BN");
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TN % 4 == 0,
                "float4 path requires BK, BN and TN divisible by 4");
  constexpr int kThreads = (BM / TM) * (BN / TN);
  static_assert(kThreads <= 1024, "too many threads per block");

  if (M <= 0 || N <= 0 || K <= 0) return false;
  if (M % BM || N % BN || K % BK || K % 4 || N % 4) return false;

  const dim3 grid(N / BN, M / BM);
  sgemm_custom_fast<BM, BN, BK, TM, TN>
      <<<grid, kThreads, 0, s>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

__device__ __forceinline__ void custom_cp_async_16(
    void* sharedDst, const void* globalSrc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const unsigned int smemAddr =
      static_cast<unsigned int>(__cvta_generic_to_shared(sharedDst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"(smemAddr), "l"(globalSrc) : "memory");
#else
  *reinterpret_cast<float4*>(sharedDst) =
      *reinterpret_cast<const float4*>(globalSrc);
#endif
}

__device__ __forceinline__ void custom_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void custom_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

template <int BM, int BN, int BK>
__device__ __forceinline__ void custom_issue_tile_cp_async(
    const float* __restrict__ A, const float* __restrict__ B,
    float* sharedA, float* sharedB, int K, int N, int k0,
    int tid, int numThreads) {
  constexpr int AVecsPerRow = BK / 4;
  constexpr int BVecsPerRow = BN / 4;

  #pragma unroll 1
  for (int v = tid; v < BM * AVecsPerRow; v += numThreads) {
    const int r = v / AVecsPerRow;
    const int c = (v % AVecsPerRow) * 4;
    const size_t globalRow = (size_t)blockIdx.y * BM + r;
    const size_t idx = globalRow * (size_t)K + (size_t)k0 + c;
    custom_cp_async_16(sharedA + (size_t)r * BK + c, A + idx);
  }

  // B tile.
  #pragma unroll 1
  for (int v = tid; v < BK * BVecsPerRow; v += numThreads) {
    const int r = v / BVecsPerRow;
    const int c = (v % BVecsPerRow) * 4;
    const size_t globalRow = (size_t)k0 + r;
    const size_t globalCol = (size_t)blockIdx.x * BN + c;
    const size_t idx = globalRow * (size_t)N + globalCol;
    custom_cp_async_16(sharedB + (size_t)r * BN + c, B + idx);
  }
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
sgemm_custom_dbuf(int M, int N, int K, float alpha,
                  const float* __restrict__ A,
                  const float* __restrict__ B, float beta,
                  float* __restrict__ C) {
  static_assert(BM % TM == 0 && BN % TN == 0,
                "TM and TN must divide BM and BN");
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TN % 4 == 0,
                "cp.async float4 path requires BK, BN and TN divisible by 4");

  constexpr int NT = (BM / TM) * (BN / TN);
  static_assert(((BM * (BK / 4) + NT - 1) / NT) +
                    ((BK * (BN / 4) + NT - 1) / NT) <= 8,
                "too many cp.async instructions per thread/group for this tile");

  __shared__ __align__(16) float As[2][BM][BK];
  __shared__ __align__(16) float Bs[2][BK][BN];

  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN);
  const int tc = tid % (BN / TN);
  float acc[TM][TN] = {};
  float ra[TM], rb[TN];

  custom_issue_tile_cp_async<BM, BN, BK>(
      A, B, &As[0][0][0], &Bs[0][0][0], K, N, 0, tid, NT);
  custom_cp_async_commit();
  custom_cp_async_wait_all();
  __syncthreads();

  int readStage = 0;
  int writeStage = 1;

  for (int k0 = BK; k0 < K; k0 += BK) {
    custom_issue_tile_cp_async<BM, BN, BK>(
        A, B, &As[writeStage][0][0], &Bs[writeStage][0][0],
        K, N, k0, tid, NT);
    custom_cp_async_commit();

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        ra[i] = As[readStage][tr * TM + i][k];
      #pragma unroll
      for (int j = 0; j < TN; ++j)
        rb[j] = Bs[readStage][k][tc * TN + j];

      #pragma unroll
      for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] += ra[i] * rb[j];
      }
    }

    custom_cp_async_wait_all();
    __syncthreads();

    readStage ^= 1;
    writeStage ^= 1;
  }

  #pragma unroll
  for (int k = 0; k < BK; ++k) {
    #pragma unroll
    for (int i = 0; i < TM; ++i)
      ra[i] = As[readStage][tr * TM + i][k];
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      rb[j] = Bs[readStage][k][tc * TN + j];

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
      #pragma unroll
      for (int j = 0; j < TN; ++j)
        acc[i][j] += ra[i] * rb[j];
    }
  }

  custom_store_c_float4<BM, BN, TM, TN>(
      N, alpha, beta, C, tr, tc, &acc[0][0]);
}

template <int BM, int BN, int BK, int TM, int TN>
bool launch_custom_dbuf(int M, int N, int K, float alpha,
                        const float* A, const float* B, float beta,
                        float* C, cudaStream_t s) {
  static_assert(BM % TM == 0 && BN % TN == 0,
                "TM and TN must divide BM and BN");
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TN % 4 == 0,
                "cp.async float4 path requires BK, BN and TN divisible by 4");
  constexpr int kThreads = (BM / TM) * (BN / TN);
  static_assert(kThreads <= 1024, "too many threads per block");

  if (M <= 0 || N <= 0 || K <= 0) return false;
  if (M % BM || N % BN || K % BK || K % 4 || N % 4) return false;

  const dim3 grid(N / BN, M / BM);
  sgemm_custom_dbuf<BM, BN, BK, TM, TN>
      <<<grid, kThreads, 0, s>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

template <int BM, int BN, int TM, int TN>
bool launch_custom_dbuf16(int M, int N, int K, float alpha,
                          const float* A, const float* B, float beta,
                          float* C, cudaStream_t s) {
  return launch_custom_dbuf<BM, BN, 16, TM, TN>(
      M, N, K, alpha, A, B, beta, C, s);
}
