// SPDX-License-Identifier: Apache-2.0
// bf16 products tokens x weights on tensor cores: Y[n,O] = X[n,K] M^T + bias, with M = W (forward, W is [O,K]) or M =
// W^T (gradient of the input, W is [K,O]). Each warp owns 16 tokens: it keeps their rows in registers and walks over
// the weights 32 columns at a time. The weights are first converted to bf16 in fragment order, so every load is
// contiguous and is shared through the L1 cache by all the warps of the SM.
//
// Beats cuBLAS when the summed dimension is small (<= 174 here) and there are many more tokens than channels.

#include "common.cuh"

// m[32-column tile][step of 16 k][half of j][thread][j%2][half]: each thread reads four words at once; pair (k, k+1) of
// column j*8+g, with g = thread/4 and k = 16 step + 8 half + 2 (thread%4)
__global__ void pack_weights(const float* __restrict__ w, const float* __restrict__ s, u32* __restrict__ m, int KS,
                             int K, int O, int transposed, int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int l = (i >> 2) & 31, e = (i >> 7) * 4 + (i & 3), p = e & 1, j = (e >> 1) & 3;
  int r = e >> 3;
  const int ks = r % KS, c = (r / KS) * 32 + j * 8 + (l >> 2), k = ks * 16 + p * 8 + (l & 3) * 2;
  float a = 0.f, b = 0.f;
  if (c < O) {
    if (k < K) a = transposed ? w[k * O + c] : w[c * K + k];
    if (k + 1 < K) b = transposed ? w[(k + 1) * O + c] : w[c * K + k + 1];
    if (s && k == K) a = s[c];
  }
  m[i] = pack2(a, b);
}

template <int G>
__device__ __forceinline__ void multiply(float (*c)[4], const u32 (*a)[4], const u32* b) {
#pragma unroll
  for (int k = 0; k < G; k++)
#pragma unroll
    for (int j = 0; j < 4; j++)
      mma(c[j], a[k], b + k * 8 + j * 2);
}

// The weight loads of the next group (G steps of 16 k) are all issued at the end of each iteration and used in the next
// one. This matters: within a single iteration ptxas pairs each load with its use and the warp waits for the L2 cache
// forty times per tile.
template <int KS>
__global__ void token_matmul(const bf16* __restrict__ x, const u32* __restrict__ m, bf16* __restrict__ y, int n, int K,
                             int O, int stride, int parts) {
  constexpr int G = KS < 11 ? KS : 11, NG = KS / G;
  __shared__ __align__(16) bf16 o[16][32];
  const int l = threadIdx.x, g = l >> 2, t = l & 3, f0 = blockIdx.x / parts * 16, rows = n - f0;
  x += (size_t)f0 * K;
  y += (size_t)f0 * O;
  const int TILES = (O + 31) / 32, t0 = TILES * (blockIdx.x % parts) / parts,
            T = TILES * (blockIdx.x % parts + 1) / parts - t0;
  int tile;
  asm("mov.u32 %0, %%smid;" : "=r"(tile));
  tile = t0 + tile * stride % T;
  int group = 0;  // each SM starts at a different tile, so that they do not all queue on the same L2 bank
  u32 a[KS][4];
  __align__(16) u32 b[G * 8];
  float c[4][4];
  m += l * 4;
#pragma unroll
  for (int i = 0; i < G * 2; i++)
    *(uint4*)&b[i * 4] = *(const uint4*)(m + ((size_t)tile * KS * 2 + i) * 128);
#pragma unroll
  for (int i = 0; i < KS * 4; i++) {
    const int k = (i >> 2) * 16 + ((i >> 1) & 1) * 8 + t * 2, r = g + (i & 1) * 8;
    a[i >> 2][i & 3] = r < rows && k < K ? *(const u32*)(x + (size_t)r * K + k) : k == K ? 0x3F80u : 0u;
  }  // column K is 1: the bias goes there
#pragma unroll
  for (int j = 0; j < 16; j++)
    c[j >> 2][j & 3] = 0.f;
#pragma unroll 1
  for (int v = T * NG; v > 0; v--) {
    if (group == 0)
      multiply<G>(c, a, b);
    else if (NG > 1 && group == 1)
      multiply<G>(c, a + (NG > 1 ? G : 0), b);
    else if (NG > 2)
      multiply<G>(c, a + (NG > 2 ? 2 * G : 0), b);
    const int c0 = tile * 32;
    const bool last = ++group == NG;
    if (last) {
      group = 0;
      tile = tile + 1 == t0 + T ? t0 : tile + 1;
    }
    const u32* p = m + (size_t)(tile * NG + group) * G * 256;
#pragma unroll
    for (int i = 0; i < G * 2; i++)
      *(uint4*)&b[i * 4] = *(const uint4*)(p + i * 128);
    if (last) {
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int r = 0; r < 2; r++)
          *(u32*)&o[r * 8 + g][j * 8 + t * 2] = pack2(c[j][r * 2], c[j][r * 2 + 1]);
#pragma unroll
      for (int j = 0; j < 16; j++)
        c[j >> 2][j & 3] = 0.f;
      __syncwarp();
      const int q = (l & 15) * 2,
                h = (l >> 4) * 8;  // four shared memory loads and eight stores of 64 contiguous bytes per row
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const u32 w = *(const u32*)&o[h + r][q];
        if (c0 + q < O && h + r < rows) *(u32*)(y + (size_t)(h + r) * O + c0 + q) = w;
      }
      __syncwarp();
    }
  }
}

template <int KS>
static void launch(const void* x, const void* m, void* y, int n, int K, int O, int parts, cudaStream_t stream) {
  token_matmul<KS>
      <<<(n + 15) / 16 * parts, 32, 0, stream>>>((const bf16*)x, (const u32*)m, (bf16*)y, n, K, O, 7, parts);
}

extern "C" int tso_matmul_words(int K, int O) {
  return ((O + 31) / 32) * ((K + 15) / 16) * 256;
}  // size of m, in 32-bit words

// with few tokens each warp does only half of the columns (parts = 2)
extern "C" int tso_matmul(const void* x, const float* w, const float* s, void* m, void* y, int n, int K, int O,
                          int transposed, void* stream_) {
  cudaStream_t stream = (cudaStream_t)stream_;
  const int KS = (K + 15) / 16, words = tso_matmul_words(K, O);
  if ((K | O) & 1 || (s && K % 16 == 0)) return -1;
  const int parts = n <= 16384 && O > 96 ? 2 : 1;
  pack_weights<<<(words + 255) / 256, 256, 0, stream>>>(w, s, (u32*)m, KS, K, O, transposed, words);
  switch (KS) {
#define C_(k)                                   \
  case k:                                       \
    launch<k>(x, m, y, n, K, O, parts, stream); \
    break;
    C_(2) C_(4) C_(11) C_(22) default : return -2;
  }
  return cudaGetLastError();
}
