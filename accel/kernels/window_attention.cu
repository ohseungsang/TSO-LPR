// SPDX-License-Identifier: Apache-2.0
// 16x16 window attention (256 tokens, heads of up to 32 channels) with relative position bias and shifted-window mask,
// forward and backward, in bf16 on tensor cores.
//
// Reads qkv [batch, h*w, 3*heads*dc] and writes [batch, h*w, heads*dc]. The image is never rolled or partitioned in
// memory: window positions, bias and mask are computed on the fly, and the gradient of the bias table is reduced inside
// the block. Each warp owns 32 rows of the attention matrix and walks over the 256 columns. The backward pass has two
// parts: rows = queries (gradients of q and of the table) and rows = keys (gradients of k and v). It uses P = exp(S -
// lse) with the lse saved by the forward pass, and s_i = gO_i . O_i.

#include "common.cuh"
constexpr int TOKENS = 256, WARPS = 8;  // tokens per window, warps per block. One block handles one (window, head) pair
constexpr float LOG2E = 1.4426950408889634f;  // table, scale and lse are kept in base 2: exp2 is a single instruction

__device__ __forceinline__ float exp2_fast(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float to_float(bf16 x) {
  return __uint_as_float((u32)x << 16);
}

__device__ __forceinline__ bf16 to_bf16(float x) {
  return (bf16)pack2(x, 0.f);
}

struct Window {
  int H, W, shift, n, heads, dc, C3, wy, wx, h;
  bool cut_y, cut_x;
  size_t base;  // the window and head handled by this block

  __device__ __forceinline__ Window(int i, int H_, int W_, int s_, int heads_, int dc_) {
    H = H_;
    W = W_;
    shift = s_;
    heads = heads_;
    dc = dc_;
    n = H * W;
    C3 = 3 * heads * dc;
    h = i % heads;
    i /= heads;
    const int nx = W / 16, nw = nx * (H / 16), v = i % nw;
    wy = v / nx;
    wx = v % nx;
    cut_y = shift && wy == H / 16 - 1;
    cut_x = shift && wx == nx - 1;
    base = (size_t)(i / nw) * n;
  }

  __device__ __forceinline__ size_t pix(int i) const {
    int y = wy * 16 + (i >> 4) + shift, x = wx * 16 + (i & 15) + shift;
    if (y >= H) y -= H;
    if (x >= W) x -= W;
    return base + (size_t)y * W + x;
  }
};

typedef u32 FragA[2][2][4];
typedef float FragC[2][4][4];  // fragments: A holds 32 rows x 32 channels, C holds 32 rows x 32 columns

__device__ __forceinline__ void load_a(FragA& a, const bf16 (*q)[32], int f0, int g, int t) {  // rows f0.. of q
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const int m = i >> 3, k = (i >> 2) & 1, r = i & 1, p = (i >> 1) & 1;
    a[m][k][r + 2 * p] = *(const u32*)&q[f0 + m * 16 + r * 8 + g][k * 16 + p * 8 + t * 2];
  }
}

// Puts c * scale in the rows of o (shared memory) owned by this warp, then writes them out with contiguous accesses.
__device__ __forceinline__ void store_rows(bf16* dst, bf16 (*o)[32], const FragC& c, const Window& G, size_t C, int f0,
                                           int l, const float* scale) {
  const int g = l >> 2, t = l & 3;
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const int m = i >> 3, k = (i >> 1) & 3, r = i & 1;
    *(u32*)&o[f0 + m * 16 + r * 8 + g][k * 8 + t * 2] =
        pack2(c[m][k][r * 2] * scale[m * 2 + r], c[m][k][r * 2 + 1] * scale[m * 2 + r]);
  }
  __syncwarp();
#pragma unroll 4
  for (int i = f0; i < f0 + 32; i++) {
    const size_t p = G.pix(i) * C + l;
    if (l < G.dc) dst[p] = o[i][l];
  }
}

// Copies the 256 tokens of q to shared memory: straight [token][channel] and/or transposed [channel][token]. Each warp
// reads 2 tokens at a time. All loads are issued together: waiting for them one by one used to take half of the time.
constexpr int LOADS = 16;  // 32 tokens per warp, two at a time

__device__ __forceinline__ void put_transposed(bf16 (*ot)[TOKENS], u32 v, int i, int k, int z) {
  const u32 u = __shfl_xor_sync(~0u, v, 16);
  *(u32*)&ot[2 * k + z][i] = z ? (u >> 16) | (v & 0xFFFF0000u) : (v & 0xFFFFu) | (u << 16);
}

__device__ __forceinline__ void fetch(u32* v, const bf16* q, const Window& G, size_t C, int i0, int k) {
  u32 a[LOADS], b[LOADS];
  const u32 odd = ((uintptr_t)q >> 1) & 1;
  const int d = 2 * k;
  const u32* p = (const u32*)(q - odd) + k;  // C is even, so the parity is the same for every row
#pragma unroll
  for (int n = 0; n < LOADS; n++)
    a[n] = d < G.dc ? *(const u32*)((const bf16*)p + G.pix(i0 + 2 * n) * C) : 0u;
  if (odd && d + 1 < G.dc) {
#pragma unroll
    for (int n = 0; n < LOADS; n++)
      b[n] = *(const u32*)((const bf16*)(p + 1) + G.pix(i0 + 2 * n) * C);
  } else {
#pragma unroll
    for (int n = 0; n < LOADS; n++)
      b[n] = 0u;
  }
#pragma unroll
  for (int n = 0; n < LOADS; n++) {
    const u32 x = odd ? (a[n] >> 16) | (b[n] << 16) : a[n];
    v[n] = d + 1 < G.dc ? x : x & 0xFFFFu;
  }
}

template <bool D, bool TR>
__device__ __forceinline__ void put(bf16 (*o)[32], bf16 (*ot)[TOKENS], const u32* v, int f0, int k, int z) {
#pragma unroll
  for (int n = 0; n < LOADS; n++) {
    if (D) *(u32*)&o[f0 + 2 * n + z][2 * k] = v[n];
    if (TR) put_transposed(ot, v[n], f0 + 2 * n, k, z);
  }
}

__device__ __forceinline__ void load_table(float* o, const float* tab, const Window& G, int th) {
  float v[4];
#pragma unroll
  for (int n = 0; n < 4; n++)
    v[n] = th + n * 256 < 961 ? tab[(th + n * 256) * G.heads + G.h] * LOG2E : 0.f;
#pragma unroll
  for (int n = 0; n < 4; n++)
    if (th + n * 256 < 961) o[th + n * 256] = v[n];
}

// S(32 rows x 8*NB columns) = A B^T, with B stored as [column][channel]
template <int NB>
__device__ __forceinline__ void matmul_abt(float (*c)[NB][4], const FragA& a, const bf16 (*B)[32], int c0, int g,
                                           int t) {
#pragma unroll
  for (int j = 0; j < NB; j++) {
    u32 b[2][2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      b[k][0] = *(const u32*)&B[c0 + j * 8 + g][k * 16 + t * 2];
      b[k][1] = *(const u32*)&B[c0 + j * 8 + g][k * 16 + t * 2 + 8];
    }
#pragma unroll
    for (int m = 0; m < 2; m++) {
      c[m][j][0] = c[m][j][1] = c[m][j][2] = c[m][j][3] = 0.f;
#pragma unroll
      for (int k = 0; k < 2; k++)
        mma(c[m][j], a[m][k], b[k]);
    }
  }
}

// O(32 rows x 32 channels) += P B, with P in C fragments (32 x 8*NB) and B stored as [channel][column]
template <int NB>
__device__ __forceinline__ void accumulate_pb(FragC& o, const float (*P)[NB][4], const bf16 (*BT)[TOKENS], int c0,
                                              int g, int t) {
#pragma unroll
  for (int k = 0; k < NB / 2; k++) {
    u32 a[2][4];
#pragma unroll
    for (int m = 0; m < 2; m++) {
      a[m][0] = pack2(P[m][2 * k][0], P[m][2 * k][1]);
      a[m][1] = pack2(P[m][2 * k][2], P[m][2 * k][3]);
      a[m][2] = pack2(P[m][2 * k + 1][0], P[m][2 * k + 1][1]);
      a[m][3] = pack2(P[m][2 * k + 1][2], P[m][2 * k + 1][3]);
    }
#pragma unroll
    for (int d = 0; d < 4; d++) {
      u32 b[2] = {*(const u32*)&BT[d * 8 + g][c0 + k * 16 + t * 2],
                  *(const u32*)&BT[d * 8 + g][c0 + k * 16 + t * 2 + 8]};
#pragma unroll
      for (int m = 0; m < 2; m++)
        mma(o[m][d], a[m], b);
    }
  }
}

// Table position: row_offset(query) - col_offset(key). Mask: query and key on different sides of the cut in the last
// window; constant per half row.
__device__ __forceinline__ int row_offset(int i) {
  return (i >> 4) * 31 + (i & 15) + 480;
}

__device__ __forceinline__ int col_offset(int j) {
  return (j >> 4) * 31 + (j & 15);
}

__device__ __forceinline__ int side(const Window& G, int i) {
  return (G.cut_y ? (i >> 6) & 2 : 0) | (G.cut_x ? (i >> 3) & 1 : 0);
}

constexpr float MASKED = -100.f * LOG2E;

extern __shared__ __align__(16) char mem[];  // more than 48 KB: it has to be requested at launch

struct ForwardMem {
  bf16 K[TOKENS][32], VT[32][TOKENS];
  float tb[961];
};  // under 49 KB and 128 registers, so that two blocks fit per SM

// The backward pass fits in 99 KB because T first holds K transposed and then Q, and V, once read, is reused for the
// diagonal sums and then for R transposed.
struct BackwardMem {
  bf16 Q[TOKENS][32], K[TOKENS][32], T[32][TOKENS], R[TOKENS][32], V[TOKENS][32];
  float tmp[WARPS][31][4], tb[961], si[TOKENS], ls[TOKENS];
};

__device__ __forceinline__ void transpose(bf16 (*o)[TOKENS], const bf16 (*q)[32], int w, int l) {
  const int k = l & 15, z = l >> 4;
#pragma unroll 8
  for (int i = w * (TOKENS / WARPS); i < (w + 1) * (TOKENS / WARPS); i += 2) {
    const u32 v = *(const u32*)&q[i + z][2 * k], u = __shfl_xor_sync(~0u, v, 16);
    *(u32*)&o[2 * k + z][i] = z ? (u >> 16) | (v & 0xFFFF0000u) : (v & 0xFFFFu) | (u << 16);
  }
}

template <bool SAVE_LSE>
__global__ __launch_bounds__(256, 2) void attention_forward(const bf16* __restrict__ qkv, const float* __restrict__ tab,
                                                            bf16* __restrict__ out, float* __restrict__ lse, int H,
                                                            int W, int shift, int heads, int dc, float scale) {
  ForwardMem& shm = *(ForwardMem*)mem;
  auto& K = shm.K;
  auto& VT = shm.VT;
  auto& tb = shm.tb;
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3, cell = blockIdx.x, f0 = w * 32;
  const Window G(cell, H, W, shift, heads, dc);
  const size_t C = G.C3;
  const bf16* q = qkv + G.h * dc;
  const float e2 = scale * LOG2E;
  FragA a;
  {
    const int k = l & 15, z = l >> 4;
    u32 v[LOADS];
    load_table(tb, tab, G, threadIdx.x);  // one array at a time: going over 128 registers leaves a single block per SM
    fetch(v, q + heads * dc * 2, G, C, f0 + z, k);
    put<false, true>(nullptr, VT, v, f0, k, z);
    __syncwarp();
    fetch(v, q, G, C, f0 + z, k);
    put<true, false>(K, nullptr, v, f0, k, z);
    __syncwarp();
    load_a(a, K, f0, g, t);
    __syncwarp();
    fetch(v, q + heads * dc, G, C, f0 + z, k);
    put<true, false>(K, nullptr, v, f0, k, z);
  }
  FragC O;
  float mx[4] = {-1e30f, -1e30f, -1e30f, -1e30f}, sum[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 32; i++)
    O[i >> 4][(i >> 2) & 3][i & 3] = 0.f;
  __syncthreads();
  for (int c0 = 0; c0 < TOKENS; c0 += 32) {
    float S[2][4][4];
    matmul_abt<4>(S, a, K, c0, g, t);
#pragma unroll
    for (int f = 0; f < 4; f++) {
      const int m = f >> 1, r = f & 1, i = f0 + m * 16 + r * 8 + g, oi = row_offset(i), li = side(G, i);
      float M = mx[f], u = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float& x = S[m][j >> 1][r * 2 + (j & 1)];
        x = x * e2 + tb[oi - col_offset(c0 + (j >> 1) * 8) - 2 * t - (j & 1)] +
            (li != side(G, c0 + (j >> 1) * 8) ? MASKED : 0.f);
        M = fmaxf(M, x);
      }
      M = fmaxf(M, __shfl_xor_sync(~0u, M, 1));
      M = fmaxf(M, __shfl_xor_sync(~0u, M, 2));
      const float rescale = exp2_fast(mx[f] - M);
      mx[f] = M;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float& x = S[m][j >> 1][r * 2 + (j & 1)];
        x = exp2_fast(x - M);
        u += x;
      }
      u += __shfl_xor_sync(~0u, u, 1);
      u += __shfl_xor_sync(~0u, u, 2);
      sum[f] = sum[f] * rescale + u;
#pragma unroll
      for (int d = 0; d < 8; d++)
        O[m][d >> 1][r * 2 + (d & 1)] *= rescale;
    }
    accumulate_pb<4>(O, S, VT, c0, g, t);
  }
  float inv[4];
#pragma unroll
  for (int f = 0; f < 4; f++) {
    inv[f] = 1.f / sum[f];
    if (SAVE_LSE && t == 0) lse[(size_t)cell * TOKENS + f0 + f * 8 + g] = mx[f] + log2f(sum[f]);
  }
  __syncthreads();
  store_rows(out + G.h * dc, K, O, G, (size_t)heads * dc, f0, l, inv);
}

constexpr int NB = 2, NK = 4;  // columns / 8 per step in the backward pass: 16 in the first part (one row of the
                               // window) and 32 in the second

__global__ void attention_backward(const bf16* __restrict__ qkv, const float* __restrict__ tab,
                                   const bf16* __restrict__ out, const float* __restrict__ lse,
                                   const bf16* __restrict__ gout, bf16* __restrict__ gqkv, float* __restrict__ gtab,
                                   int H, int W, int shift, int heads, int dc, float scale) {
  BackwardMem& shm = *(BackwardMem*)mem;
  auto& Q = shm.Q;
  auto& K = shm.K;
  auto& KT = shm.T;
  auto& QT = shm.T;
  auto& V = shm.V;
  auto& R = shm.R;
  auto& tb = shm.tb;
  auto& si = shm.si;
  auto& lt = shm.ls;
  auto& tmp = shm.tmp;
  float (*diag)[17][31] = (float (*)[17][31])V;
  bf16(*RT)[TOKENS] = (bf16(*)[TOKENS])V;
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3, cell = blockIdx.x, f0 = w * 32;
  const Window G(cell, H, W, shift, heads, dc);
  const size_t C = G.C3, C1 = (size_t)heads * dc;
  const bf16* q = qkv + G.h * dc;
  const float e2 = scale * LOG2E;
  {
    const int k = l & 15, z = l >> 4;
    u32 v[5][LOADS];
    const bf16 *r = gout + G.h * dc, *o_ = out + G.h * dc;
    const float le = lse[(size_t)cell * TOKENS + threadIdx.x];
    fetch(v[0], q, G, C, f0 + z, k);
    fetch(v[1], q + C1, G, C, f0 + z, k);
    fetch(v[2], q + 2 * C1, G, C, f0 + z, k);
    fetch(v[3], r, G, C1, f0 + z, k);
    fetch(v[4], o_, G, C1, f0 + z, k);
    load_table(tb, tab, G, threadIdx.x);
    lt[threadIdx.x] = le;
    put<true, false>(Q, nullptr, v[0], f0, k, z);
    put<true, true>(K, KT, v[1], f0, k, z);
    put<true, false>(V, nullptr, v[2], f0, k, z);
    put<true, false>(R, nullptr, v[3], f0, k, z);
#pragma unroll
    for (int n = 0; n < LOADS; n++) {
      float u = to_float((bf16)v[3][n]) * to_float((bf16)v[4][n]) +
                to_float((bf16)(v[3][n] >> 16)) *
                    to_float((bf16)(v[4][n] >> 16));  // gradient of the output times the output, per row
#pragma unroll
      for (int o = 8; o; o >>= 1)
        u += __shfl_xor_sync(~0u, u, o);
      if (k == 0) si[f0 + 2 * n + z] = u;
    }
  }
  FragC gq;
  float prev[2][2][2];
#pragma unroll
  for (int i = 0; i < 32; i++)
    gq[i >> 4][(i >> 2) & 3][i & 3] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++)
    prev[i >> 2][(i >> 1) & 1][i & 1] = 0.f;
  FragA a, b;
  float ls[4], sf[4], diag_row[17];
  tmp[w][min(l, 30)][0] = tmp[w][min(l, 30)][1] = tmp[w][min(l, 30)][2] = tmp[w][min(l, 30)][3] = 0.f;
  __syncthreads();
  load_a(a, Q, f0, g, t);
  load_a(b, R, f0, g, t);
#pragma unroll
  for (int f = 0; f < 4; f++) {
    ls[f] = lt[f0 + f * 8 + g];
    sf[f] = si[f0 + f * 8 + g];
  }
  for (int y = 0; y <= 16; y++) {
    float S[2][NB][4];  // y: window row of the keys; step 16 only closes the last diagonal
    if (y < 16) {
      const int c0 = y * 16;
      float P[2][NB][4];
      matmul_abt<NB>(P, a, K, c0, g, t);
      matmul_abt<NB>(S, b, V, c0, g, t);
#pragma unroll
      for (int f = 0; f < 4; f++) {
        const int m = f >> 1, r = f & 1, i = f0 + f * 8 + g, oi = row_offset(i) - col_offset(c0) - 2 * t,
                  li = side(G, i);
#pragma unroll
        for (int j = 0; j < 2 * NB; j++) {
          const int e = r * 2 + (j & 1);
          const float masked = (li != side(G, c0 + (j >> 1) * 8) ? MASKED : 0.f) - ls[f];
          S[m][j >> 1][e] =
              exp2_fast(P[m][j >> 1][e] * e2 + tb[oi - (j >> 1) * 8 - (j & 1)] + masked) * (S[m][j >> 1][e] - sf[f]);
        }
      }
      accumulate_pb<NB>(gq, S, KT, c0, g, t);
    }
    // diagonal dy: even rows with the keys of the previous row + odd rows with the keys of this one
    float z[2][2][2];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int r = i >> 2, j = (i >> 1) & 1, e = i & 1;
      z[r][j][e] = prev[r][j][e] + (y < 16 ? S[1][j][r * 2 + e] : 0.f);
      if (y < 16) prev[r][j][e] = S[0][j][r * 2 + e];
    }
    const int x0 = g - 2 * t + 15;  // xi - xj + 15 for r = j, e = 0
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const float v[3] = {z[0][1][e], z[0][0][e] + z[1][1][e], z[1][0][e]};
#pragma unroll
      for (int o = 0; o < 3; o++) {
        __syncwarp();
        tmp[w][x0 - e + (o - 1) * 8][t] += v[o];
      }
    }
    __syncwarp();
    if (l < 31) {
      diag_row[y] = tmp[w][l][0] + tmp[w][l][1] + tmp[w][l][2] + tmp[w][l][3];
      tmp[w][l][0] = tmp[w][l][1] = tmp[w][l][2] = tmp[w][l][3] = 0.f;
    }
    __syncwarp();
  }
  __syncthreads();
  load_a(a, K, f0, g, t);
  load_a(b, V, f0, g, t);
  const float es[4] = {scale, scale, scale, scale}, one[4] = {1, 1, 1, 1};
  store_rows(gqkv + G.h * dc, K, gq, G, C, f0, l, es);
  __syncthreads();
  if (l < 31) {
#pragma unroll
    for (int y = 0; y < 17; y++)
      diag[w][y][l] = diag_row[y];
  }
  __syncthreads();
  // diag[w][y]: yi - yj = 2 w + 1 - y
  for (int k = threadIdx.x; k < 961; k += WARPS * 32) {
    const int dy = k / 31 - 15, dx = k % 31;
    float u = 0.f;
#pragma unroll
    for (int o = 0; o < WARPS; o++) {
      const int y = 2 * o + 1 - dy;
      if (y >= 0 && y <= 16) u += diag[o][y][dx];
    }
    if (u != 0.f) atomicAdd(gtab + k * heads + G.h, u);
  }
  __syncthreads();
  transpose(QT, Q, w, l);
  transpose(RT, R, w, l);
  __syncthreads();
  FragC gk, gv;  // second part: each warp owns 32 keys
#pragma unroll
  for (int i = 0; i < 32; i++)
    gk[i >> 4][(i >> 2) & 3][i & 3] = gv[i >> 4][(i >> 2) & 3][i & 3] = 0.f;
  int oj[4], lj[4];
#pragma unroll
  for (int f = 0; f < 4; f++) {
    oj[f] = col_offset(f0 + f * 8 + g);
    lj[f] = side(G, f0 + f * 8 + g);
  }
  for (int c0 = 0; c0 < TOKENS; c0 += NK * 8) {
    float P[2][NK][4], S[2][NK][4];
    matmul_abt<NK>(P, a, Q, c0, g, t);
    matmul_abt<NK>(S, b, R, c0, g, t);
#pragma unroll
    for (int j = 0; j < 2 * NK; j++) {
      const int i = c0 + (j >> 1) * 8 + t * 2 + (j & 1);
      const float s_ = si[i], le = lt[i];
      const int oi = row_offset(i), li = side(G, i);
#pragma unroll
      for (int f = 0; f < 4; f++) {
        const int m = f >> 1, e = (f & 1) * 2 + (j & 1);
        float& p = P[m][j >> 1][e];
        p = exp2_fast(p * e2 + tb[oi - oj[f]] + (li != lj[f] ? MASKED : 0.f) - le);
        S[m][j >> 1][e] = p * (S[m][j >> 1][e] - s_);
      }
    }
    accumulate_pb<NK>(gv, P, (const bf16(*)[TOKENS])RT, c0, g, t);
    accumulate_pb<NK>(gk, S, QT, c0, g, t);
  }
  store_rows(gqkv + G.h * dc + C1, K, gk, G, C, f0, l, es);
  store_rows(gqkv + G.h * dc + 2 * C1, K, gv, G, C, f0, l, one);
}

extern "C" int tso_attention_forward(const void* qkv, const float* tab, void* out, float* lse, int B, int H, int W,
                                     int shift, int heads, int dc, float scale, void* stream) {
  const int g = B * (H / 16) * (W / 16) * heads;
  static bool ready = false;
  if (!ready) {
    cudaFuncSetAttribute(attention_forward<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(ForwardMem));
    cudaFuncSetAttribute(attention_forward<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(ForwardMem));
    ready = true;
  }
  if (lse)
    attention_forward<true><<<g, 32 * WARPS, sizeof(ForwardMem), (cudaStream_t)stream>>>(
        (const bf16*)qkv, tab, (bf16*)out, lse, H, W, shift, heads, dc, scale);
  else
    attention_forward<false><<<g, 32 * WARPS, sizeof(ForwardMem), (cudaStream_t)stream>>>(
        (const bf16*)qkv, tab, (bf16*)out, lse, H, W, shift, heads, dc, scale);
  return cudaGetLastError();
}

extern "C" int tso_attention_backward(const void* qkv, const float* tab, const void* out, const float* lse,
                                      const void* gout, void* gqkv, float* gtab, int B, int H, int W, int shift,
                                      int heads, int dc, float scale, void* stream) {
  const int g = B * (H / 16) * (W / 16) * heads;
  static bool ready = false;
  if (!ready) {
    cudaFuncSetAttribute(attention_backward, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(BackwardMem));
    ready = true;
  }
  attention_backward<<<g, 32 * WARPS, sizeof(BackwardMem), (cudaStream_t)stream>>>(
      (const bf16*)qkv, tab, (const bf16*)out, lse, (const bf16*)gout, (bf16*)gqkv, gtab, H, W, shift, heads, dc,
      scale);
  return cudaGetLastError();
}
