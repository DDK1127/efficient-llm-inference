#pragma once
// =============================================================================
//  custom.cuh  --  Your own optimized kernels (Part 4)
// =============================================================================
//  Row-major, FP32:  C (MxN) = alpha * A (MxK) @ B (KxN) + beta * C
//  YOU EDIT THIS FILE.
// =============================================================================
#include <cstdint>
#include "../common.cuh"

// -----------------------------------------------------------------------------
// Step 1: reg2d + float4 (128-bit) global loads for the A / B tiles.
// Everything else (As transposed, outer product, write-back) is identical to
// sgemm_reg2d.
// -----------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    sgemm_vec4(int M, int N, int K, float alpha, const float* __restrict__ A,
               const float* __restrict__ B, float beta,
               float* __restrict__ C) {
  constexpr int NT = (BM / TM) * (BN / TN);
  static_assert(BK % 4 == 0 && BN % 4 == 0, "float4 needs multiples of 4");
  static_assert((BM * BK / 4) % NT == 0 && (BK * BN / 4) % NT == 0,
                "each thread loads a whole number of float4");
  __shared__ __align__(16) float As[BK][BM];
  __shared__ __align__(16) float Bs[BK][BN];
  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN), tc = tid % (BN / TN);
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  float acc[TM][TN] = {};
  float ra[TM], rb[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    // A tile: BM rows x (BK/4) float4 per row; store transposed into As[k][m]
    for (int i = tid; i < BM * BK / 4; i += NT) {
      const int m = i / (BK / 4), kq = (i % (BK / 4)) * 4;
      const float4 a = *reinterpret_cast<const float4*>(
          &A[(size_t)(row0 + m) * K + k0 + kq]);
      As[kq + 0][m] = a.x;
      As[kq + 1][m] = a.y;
      As[kq + 2][m] = a.z;
      As[kq + 3][m] = a.w;
    }
    // B tile: BK rows x (BN/4) float4 per row; store as float4 into Bs[k][n]
    for (int i = tid; i < BK * BN / 4; i += NT) {
      const int kk = i / (BN / 4), nq = (i % (BN / 4)) * 4;
      *reinterpret_cast<float4*>(&Bs[kk][nq]) =
          *reinterpret_cast<const float4*>(&B[(size_t)(k0 + kk) * N + col0 + nq]);
    }
    __syncthreads();
    for (int k = 0; k < BK; ++k) {
      for (int i = 0; i < TM; ++i) ra[i] = As[k][tr * TM + i];
      for (int j = 0; j < TN; ++j) rb[j] = Bs[k][tc * TN + j];
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i) {
    const size_t r = (size_t)(row0 + tr * TM + i);
    for (int j = 0; j < TN; ++j) {
      const size_t idx = r * N + col0 + tc * TN + j;
      C[idx] = alpha * acc[i][j] + beta * C[idx];
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
bool launch_vec4(int M, int N, int K, float alpha, const float* A,
                 const float* B, float beta, float* C, cudaStream_t s) {
  constexpr int kThreads = (BM / TM) * (BN / TN);
  if (M % BM || N % BN || K % BK) return false;
  // float4 loads need 16-byte aligned base pointers
  if (reinterpret_cast<std::uintptr_t>(A) % 16 ||
      reinterpret_cast<std::uintptr_t>(B) % 16) return false;
  dim3 grid(N / BN, M / BM);
  sgemm_vec4<BM, BN, BK, TM, TN>
      <<<grid, kThreads, 0, s>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}
// -----------------------------------------------------------------------------
// Step 2: custom_vec4 + double buffering.
// Two shared-memory buffers: while computing on buffer `buf`, the next tile's
// float4 global loads are already in flight (held in registers) and are stored
// into buffer `buf ^ 1` after the compute. One __syncthreads() per K-step.
// __launch_bounds__(NT, 2) keeps registers <= 128 so 2 blocks/SM still fit.
// -----------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), 2)
    sgemm_vec4_dbuf(int M, int N, int K, float alpha,
                    const float* __restrict__ A, const float* __restrict__ B,
                    float beta, float* __restrict__ C) {
  constexpr int NT = (BM / TM) * (BN / TN);
  constexpr int A_LD = BM * BK / 4 / NT;  // float4 per thread for A
  constexpr int B_LD = BK * BN / 4 / NT;  // float4 per thread for B
  static_assert(BK % 4 == 0 && BN % 4 == 0, "float4 needs multiples of 4");
  static_assert(A_LD * NT * 4 == BM * BK && B_LD * NT * 4 == BK * BN,
                "each thread loads a whole number of float4");
  __shared__ __align__(16) float As[2][BK][BM];
  __shared__ __align__(16) float Bs[2][BK][BN];
  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN), tc = tid % (BN / TN);
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  float acc[TM][TN] = {};
  float ra[TM], rb[TN];
  float4 pa[A_LD], pb[B_LD];  // prefetch registers

  auto load_global = [&](int k0) {
#pragma unroll
    for (int l = 0; l < A_LD; ++l) {
      const int i = tid + l * NT;
      const int m = i / (BK / 4), kq = (i % (BK / 4)) * 4;
      pa[l] = *reinterpret_cast<const float4*>(
          &A[(size_t)(row0 + m) * K + k0 + kq]);
    }
#pragma unroll
    for (int l = 0; l < B_LD; ++l) {
      const int i = tid + l * NT;
      const int kk = i / (BN / 4), nq = (i % (BN / 4)) * 4;
      pb[l] = *reinterpret_cast<const float4*>(
          &B[(size_t)(k0 + kk) * N + col0 + nq]);
    }
  };
  auto store_smem = [&](int buf) {
#pragma unroll
    for (int l = 0; l < A_LD; ++l) {
      const int i = tid + l * NT;
      const int m = i / (BK / 4), kq = (i % (BK / 4)) * 4;
      As[buf][kq + 0][m] = pa[l].x;
      As[buf][kq + 1][m] = pa[l].y;
      As[buf][kq + 2][m] = pa[l].z;
      As[buf][kq + 3][m] = pa[l].w;
    }
#pragma unroll
    for (int l = 0; l < B_LD; ++l) {
      const int i = tid + l * NT;
      const int kk = i / (BN / 4), nq = (i % (BN / 4)) * 4;
      *reinterpret_cast<float4*>(&Bs[buf][kk][nq]) = pb[l];
    }
  };

  load_global(0);
  store_smem(0);
  __syncthreads();
  int buf = 0;
  for (int k0 = 0; k0 < K; k0 += BK) {
    const bool has_next = k0 + BK < K;
    if (has_next) load_global(k0 + BK);  // next tile: loads in flight
    for (int k = 0; k < BK; ++k) {       // compute on current buffer
      for (int i = 0; i < TM; ++i) ra[i] = As[buf][k][tr * TM + i];
      for (int j = 0; j < TN; ++j) rb[j] = Bs[buf][k][tc * TN + j];
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }
    if (has_next) store_smem(buf ^ 1);   // fill the other buffer
    __syncthreads();
    buf ^= 1;
  }
  for (int i = 0; i < TM; ++i) {
    const size_t r = (size_t)(row0 + tr * TM + i);
    for (int j = 0; j < TN; ++j) {
      const size_t idx = r * N + col0 + tc * TN + j;
      C[idx] = alpha * acc[i][j] + beta * C[idx];
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
bool launch_vec4_dbuf(int M, int N, int K, float alpha, const float* A,
                      const float* B, float beta, float* C, cudaStream_t s) {
  constexpr int kThreads = (BM / TM) * (BN / TN);
  if (M % BM || N % BN || K % BK) return false;
  if (reinterpret_cast<std::uintptr_t>(A) % 16 ||
      reinterpret_cast<std::uintptr_t>(B) % 16) return false;
  dim3 grid(N / BN, M / BM);
  sgemm_vec4_dbuf<BM, BN, BK, TM, TN>
      <<<grid, kThreads, 0, s>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}
