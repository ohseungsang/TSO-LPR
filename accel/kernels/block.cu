// SPDX-License-Identifier: Apache-2.0
// Per-token kernels and depthwise convolutions of a MambaIRv2 layer, forward and backward. Each one does in a single
// pass over memory what PyTorch does with several small kernels. Used by block.py.

#include <cuda_runtime.h>
#include <stdint.h>
typedef uint16_t bf16;
typedef uint32_t u32;
#define EACH_K for (int k = 0; k < K; k++)
#define UNROLL _Pragma("unroll")

__device__ __forceinline__ float to_float(bf16 x) {
  return __uint_as_float((u32)x << 16);
}

__device__ __forceinline__ bf16 to_bf16(float f) {
  u32 u = __float_as_uint(f);
  return (bf16)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float warp_sum(float v) {
  UNROLL
  for (int o = 16; o; o >>= 1)
    v += __shfl_xor_sync(~0u, v, o);
  return v;
}

// Normal CDF with absolute error < 1e-7 (Abramowitz & Stegun 7.1.26) and a single exponential, shared with the
// derivative of GELU
__device__ __forceinline__ float normal_cdf(float x, float& ex) {
  ex = expf(-.5f * x * x);
  const float t = 1.f / (1.f + .23164190f * fabsf(x)),
              q = .5f * t * ex *
                  (.254829592f + t * (-.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  return x >= 0.f ? 1.f - q : q;
}

__device__ __forceinline__ float gelu(float x) {
  float e;
  return x * normal_cdf(x, e);
}

__device__ __forceinline__ float dgelu(float x) {
  float e;
  const float f = normal_cdf(x, e);
  return f + x * .3989422804014327f * e;
}

__device__ __forceinline__ float gelu2(float x, float& dg) {
  float e;
  const float f = normal_cdf(x, e);
  dg = f + x * .3989422804014327f * e;
  return x * f;
}

__device__ __forceinline__ float sigmoid(float x) {
  return 1.f / (1.f + expf(-x));
}

constexpr int WARPS = 8;  // warps per block: one token per warp, 32 channels at a time

// t = [a + sa] + b [+ e * s];  y = LayerNorm(t) in bf16. t is written only if requested.
template <int K, bool HA, bool HE, bool HY>
__global__ void norm_forward(const bf16* __restrict__ a, const float* __restrict__ sa, const float* __restrict__ b,
                             const float* __restrict__ e, const float* __restrict__ s, const float* __restrict__ w,
                             const float* __restrict__ bi, float* __restrict__ t, bf16* __restrict__ y, int n, int C) {
  const int l = threadIdx.x & 31, i = blockIdx.x * WARPS + (threadIdx.x >> 5);
  if (i >= n) return;
  const size_t o = (size_t)i * C;
  float v[K], u[K], z[K], m = 0.f;
  UNROLL
  EACH_K {
    const int c = l + 32 * k;
    v[k] = u[k] = z[k] = 0.f;
    if (c < C) {
      v[k] = b[o + c];
      if (HA) u[k] = to_float(a[o + c]);
      if (HE) z[k] = e[o + c];
    }
  }
  UNROLL
  EACH_K {
    const int c = l + 32 * k;
    if (c < C) {
      if (HA) v[k] += u[k] + sa[c];
      if (HE) v[k] += z[k] * s[c];
      m += v[k];
    }
  }
  if (t) {
    UNROLL
    EACH_K {
      const int c = l + 32 * k;
      if (c < C) t[o + c] = v[k];
    }
  }
  if (HY) {
    m = warp_sum(m) / C;
    float q = 0.f;
    UNROLL
    EACH_K {
      if (l + 32 * k < C) {
        v[k] -= m;
        q += v[k] * v[k];
      }
    }
    const float r = rsqrtf(warp_sum(q) / C + 1e-5f);
    UNROLL
    EACH_K {
      const int c = l + 32 * k;
      if (c < C) y[o + c] = to_bf16(v[k] * r * w[c] + bi[c]);
    }
  }
}

// G = P [+ Q * s] [+ backward of LayerNorm(x) with g1 [+ g2]]; g16 = G in bf16. Accumulates gw, gb (of the norm), gs =
// sum G, ge = sum Q * x (gradient of the scale s).
template <int K, bool HN, bool H2, bool HP, bool HQ>
__global__ void norm_backward(const bf16* __restrict__ g1, const bf16* __restrict__ g2, const float* __restrict__ x,
                              const float* __restrict__ w, const float* __restrict__ P, const float* __restrict__ Q,
                              const float* __restrict__ s, float* __restrict__ G, bf16* __restrict__ g16,
                              float* __restrict__ gw, float* __restrict__ gb, float* __restrict__ gs,
                              float* __restrict__ ge, int n, int C, int TK) {
  __shared__ float sh[WARPS][4][32];
  const int l = threadIdx.x & 31, r = threadIdx.x >> 5;
  float aw[K], ag[K], as[K], ae[K], wc[K], sc[K];
  UNROLL
  EACH_K {
    const int c = l + 32 * k;
    aw[k] = ag[k] = as[k] = ae[k] = 0.f;
    wc[k] = HN && c < C ? w[c] : 0.f;
    sc[k] = HQ && c < C ? s[c] : 0.f;
  }
  for (int q = 0; q < TK; q++) {
    const int i = (blockIdx.x * TK + q) * WARPS + r;
    if (i >= n) break;
    const size_t o = (size_t)i * C;
    float g[K], h[K], v[K], p[K], u[K];
    UNROLL
    EACH_K {
      const int c = l + 32 * k;
      g[k] = h[k] = v[k] = p[k] = u[k] = 0.f;
      if (c < C) {
        if (HN) {
          g[k] = to_float(g1[o + c]);
          v[k] = x[o + c];
        }
        if (H2) h[k] = to_float(g2[o + c]);
        if (HP) p[k] = P[o + c];
        if (HQ) u[k] = Q[o + c];
      }
    }
    if (HQ) {
      UNROLL
      EACH_K {
        ae[k] += u[k] * v[k];
        p[k] += u[k] * sc[k];
      }
    }
    if (HN) {
      float m = 0.f, d = 0.f, mz = 0.f, mzy = 0.f;
      UNROLL
      EACH_K {
        if (H2) g[k] += h[k];
        m += v[k];
      }
      m = warp_sum(m) / C;
      UNROLL
      EACH_K {
        if (l + 32 * k < C) {
          v[k] -= m;
          d += v[k] * v[k];
        }
      }
      const float rs = rsqrtf(warp_sum(d) / C + 1e-5f);
      UNROLL
      EACH_K {
        v[k] *= rs;
        aw[k] += g[k] * v[k];
        ag[k] += g[k];
        g[k] *= wc[k];
        mz += g[k];
        mzy += g[k] * v[k];
      }
      mz = warp_sum(mz) / C;
      mzy = warp_sum(mzy) / C;
      UNROLL
      EACH_K p[k] += rs * (g[k] - mz - v[k] * mzy);
    }
    UNROLL
    EACH_K {
      const int c = l + 32 * k;
      if (c < C) {
        if (G) G[o + c] = p[k];
        if (g16) g16[o + c] = to_bf16(p[k]);
        as[k] += p[k];
      }
    }
  }
  float* const D[4] = {HN ? gw : nullptr, HN ? gb : nullptr, gs, HQ ? ge : nullptr};
  for (int k = 0; k < K; k++) {
    __syncthreads();
    sh[r][0][l] = aw[k];
    sh[r][1][l] = ag[k];
    sh[r][2][l] = as[k];
    sh[r][3][l] = ae[k];
    __syncthreads();
    const int c = l + 32 * k;
    if (r < 4 && c < C && D[r]) {
      float t = 0.f;
      UNROLL
      for (int j = 0; j < WARPS; j++)
        t += sh[j][r][l];
      atomicAdd(D[r] + c, t);
    }
  }
}

// gs[c] = sum of g over each column
__global__ void column_sums(const bf16* __restrict__ g, float* __restrict__ gs, int n, int C) {
  __shared__ float sh[WARPS][32];
  const int l = threadIdx.x & 31, r = threadIdx.x >> 5;
  for (int c = blockIdx.y * 32 + l, once = 1; once; once = 0) {
    float a = 0.f;
    if (c < C)
      for (int q = 0; q < 64; q++) {
        const int i = (blockIdx.x * 64 + q) * WARPS + r;
        if (i >= n) break;
        a += to_float(g[(size_t)i * C + c]);
      }
    sh[r][l] = a;
    __syncthreads();
    if (r == 0 && c < C) {
      float t = 0.f;
      for (int j = 0; j < WARPS; j++)
        t += sh[j][l];
      atomicAdd(gs + c, t);
    }
  }
}

// K x K depthwise convolution together with what surrounds it. x = a + b.
//   FFN:   e = gelu(x), d = conv(e) + s, u = e + gelu(d)        gate: e = x, d = conv(e) + s, u = e * sigmoid(d)
// A block covers the 16 image rows and 32 channels: each warp computes its row once and shares it. K columns per step,
// two buffers, one barrier per step.
constexpr int ROWS = 16;

template <int K>
struct Stencil {
  float v[K][K];

  __device__ __forceinline__ void push(int k, const float (*sh)[K][32], int l) {
    UNROLL
    for (int i = 0; i < K; i++)
      v[i][(k + K / 2) % K] = sh[i][k][l];
  }

  __device__ __forceinline__ float at(int k, int i, int j) const { return v[i][(k + j - K / 2 + K) % K]; }
};

template <int K, bool FFN>
__global__ void __launch_bounds__(32 * ROWS, K == 3 ? 3 : 1)
    conv_forward(const bf16* __restrict__ a, const float* __restrict__ b, const float* __restrict__ p,
                 const float* __restrict__ s, bf16* __restrict__ u, bf16* __restrict__ d, int W, int C) {
  constexpr int R = K / 2;
  __shared__ float sh[2][ROWS + K - 1][K][32];
  const int l = threadIdx.x & 31, r = threadIdx.x >> 5, c = blockIdx.x * 32 + l;
  const bool valid = c < C;
  const size_t o = ((size_t)blockIdx.y * ROWS + r) * W * C + c;
  float q[K * K];
  const float bb = valid ? b[c] : 0.f, ss = valid ? s[c] : 0.f;
  Stencil<K> t;
  bf16 nx[K], cu[K];
  UNROLL
  for (int i = 0; i < K * K; i++)
    q[i] = valid ? p[(size_t)c * K * K + i] : 0.f;
  UNROLL
  EACH_K {
    const int w = R - K + k;
    nx[k] = valid && w >= 0 && w < W ? a[o + w * C] : 0;
  }
  if (r < K - 1) {
    UNROLL
    EACH_K {
      const int f = r < R ? r : ROWS + r;
      sh[0][f][k][l] = sh[1][f][k][l] = 0.f;
    }
  }
  for (int j = -1; j * K < W; j++) {
    UNROLL
    EACH_K {
      cu[k] = nx[k];
      const int w = (j + 1) * K + R + k;
      nx[k] = valid && w < W ? a[o + w * C] : 0;
    }
    UNROLL
    EACH_K {
      const int w = j * K + R + k;
      float x = 0.f;
      if (w >= 0 && w < W) {
        x = to_float(cu[k]) + bb;
        if (FFN) x = gelu(x);
      }
      sh[j & 1][r + R][k][l] = x;
    }
    __syncthreads();
    const float (*view)[K][32] = sh[j & 1] + r;
    UNROLL
    EACH_K {
      t.push(k, view, l);
      const int w = j * K + k;
      if (j >= 0 && w < W && valid) {
        float z = ss;
        UNROLL
        for (int i = 0; i < K * K; i++)
          z += q[i] * t.at(k, i / K, i % K);
        const float e = t.at(k, R, R);
        u[o + w * C] = to_bf16(FFN ? e + gelu(z) : e * sigmoid(z));
        if (d) d[o + w * C] = to_bf16(z);
      }
    }
  }
}

// Backward: gu = g1 [+ g2]. Returns gx (gradient of x, that is, of a) and accumulates gp (C, K, K), gs and gb.
template <int K, bool FFN>
__global__ void __launch_bounds__(32 * ROWS, 1)
    conv_backward(const bf16* __restrict__ g1, const bf16* __restrict__ g2, const bf16* __restrict__ a,
                  const float* __restrict__ b, const bf16* __restrict__ d, const float* __restrict__ p,
                  bf16* __restrict__ gx, float* __restrict__ gp, float* __restrict__ gs, float* __restrict__ gb, int W,
                  int C) {
  constexpr int R = K / 2, NV = K * K + 2;
  __shared__ float sh[2][ROWS + K - 1][K][32];
  const int l = threadIdx.x & 31, r = threadIdx.x >> 5, c = blockIdx.x * 32 + l;
  const bool valid = c < C;
  const size_t o = ((size_t)blockIdx.y * ROWS + r) * W * C + c;
  float q[K * K], ac[NV], gu[K], xx[K], dd[K];
  const float bb = valid ? b[c] : 0.f;
  Stencil<K> t;
  bf16 n1[K], n2[K], na[K], nd[K], c1[K], c2[K], ca[K], cd[K];
  UNROLL
  for (int i = 0; i < K * K; i++)
    q[i] = valid ? p[(size_t)c * K * K + K * K - 1 - i] : 0.f;
  UNROLL
  for (int i = 0; i < NV; i++)
    ac[i] = 0.f;
#define FETCH(w_)                            \
  {                                          \
    const int w = w_;                        \
    const bool h = valid && w >= 0 && w < W; \
    const size_t z = o + (h ? w : 0) * C;    \
    n1[k] = h ? g1[z] : 0;                   \
    n2[k] = g2 && h ? g2[z] : 0;             \
    na[k] = h ? a[z] : 0;                    \
    nd[k] = h ? d[z] : 0;                    \
  }
  UNROLL
  EACH_K FETCH(R - K + k) if (r < K - 1) {
    UNROLL
    EACH_K {
      const int f = r < R ? r : ROWS + r;
      sh[0][f][k][l] = sh[1][f][k][l] = 0.f;
    }
  }
  for (int j = -1; j * K < W; j++) {
    float G[K], X[K], D[K];
    UNROLL
    EACH_K {
      c1[k] = n1[k];
      c2[k] = n2[k];
      ca[k] = na[k];
      cd[k] = nd[k];
    }
    UNROLL
    EACH_K FETCH((j + 1) * K + R + k) UNROLL
    EACH_K {
      const int w = j * K + R + k;
      const bool h = valid && w >= 0 && w < W;
      G[k] = to_float(c1[k]) + to_float(c2[k]);
      X[k] = to_float(ca[k]) + bb;
      D[k] = to_float(cd[k]);
      float z;
      if (FFN)
        z = G[k] * dgelu(D[k]);
      else {
        const float f = sigmoid(D[k]);
        z = G[k] * X[k] * f * (1.f - f);
      }
      sh[j & 1][r + R][k][l] = h ? z : 0.f;
    }
    __syncthreads();
    const float (*view)[K][32] = sh[j & 1] + r;
    UNROLL
    EACH_K {
      t.push(k, view, l);
      gu[(k + R) % K] = G[k];
      xx[(k + R) % K] = X[k];
      dd[(k + R) % K] = D[k];
      const int w = j * K + k;
      if (j >= 0 && w < W && valid) {
        float z = 0.f;
        const float x = xx[k];
        float e = x, dg = 0.f;
        if (FFN) e = gelu2(x, dg);
        UNROLL
        for (int i = 0; i < K * K; i++) {
          const float y = t.at(k, i / K, i % K);
          z += q[i] * y;
          ac[i] += e * y;
        }
        const float f = FFN ? (gu[k] + z) * dg : gu[k] * sigmoid(dd[k]) + z;
        ac[K * K] += t.at(k, R, R);
        ac[K * K + 1] += f;
        gx[o + w * C] = to_bf16(f);
      }
    }
  }
  float (*z)[2 * K][32] = (float (*)[2 * K][32]) sh;  // fits: 16 x 2K <= 2 (16 + K - 1) K
  for (int i0 = 0; i0 < NV; i0 += 2 * K) {
    __syncthreads();
    UNROLL
    for (int i = 0; i < 2 * K; i++)
      z[r][i][l] = i0 + i < NV ? ac[(i0 + i) % NV] : 0.f;
    __syncthreads();
    const int i = i0 + r;
    if (r < 2 * K && i < NV && valid) {
      float y = 0.f;
      UNROLL
      for (int f = 0; f < ROWS; f++)
        y += z[f][r][l];
      atomicAdd(i < K * K ? gp + (size_t)c * K * K + K * K - 1 - i : i == K * K ? gs + c : gb + c, y);
    }
  }
}

// Routing: logits = l + s (128), hard Gumbel with its own noise (seed, token, thread); idx = chosen route, prompt =
// table[idx]
__device__ __forceinline__ void gumbel_noise(float (&g)[4], const int64_t* seed, u32 i, u32 l) {
  u32 c0 = i, c1 = l, c2 = 0, c3 = 0, k0 = (u32)seed[0], k1 = (u32)seed[1];
  UNROLL
  for (int r = 0; r < 10; r++) {
    const u32 h0 = __umulhi(0xD2511F53u, c0), l0 = 0xD2511F53u * c0, h1 = __umulhi(0xCD9E8D57u, c2),
              l1 = 0xCD9E8D57u * c2;
    c0 = h1 ^ c1 ^ k0;
    c1 = l1;
    c2 = h0 ^ c3 ^ k1;
    c3 = l0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  const u32 c[4] = {c0, c1, c2, c3};
  UNROLL
  for (int k = 0; k < 4; k++)
    g[k] = -logf(-log1pf(-((c[k] >> 9) + .5f) * 1.1920928955078125e-07f));
}  // log1pf: the fast logarithm can return 0 near 1, which would become an infinity

__global__ void route_forward(const bf16* __restrict__ logits, const float* __restrict__ s,
                              const float* __restrict__ table, const int64_t* __restrict__ seed,
                              int64_t* __restrict__ idx, float* __restrict__ prompt, int n) {
  const int l = threadIdx.x & 31, i = blockIdx.x * WARPS + (threadIdx.x >> 5);
  if (i >= n) return;
  float g[4], m = -1e30f;
  int a = 0;
  gumbel_noise(g, seed, i, l);
  UNROLL
  for (int k = 0; k < 4; k++) {
    const int c = l + 32 * k;
    const float z = to_float(logits[(size_t)i * 128 + c]) + s[c] + g[k];
    if (z > m) {
      m = z;
      a = c;
    }
  }
  UNROLL
  for (int o = 16; o; o >>= 1) {
    const float z = __shfl_xor_sync(~0u, m, o);
    const int b = __shfl_xor_sync(~0u, a, o);
    if (z > m || (z == m && b < a)) {
      m = z;
      a = b;
    }
  }
  if (l == 0) idx[i] = a;
  if (l < 16) prompt[(size_t)i * 16 + l] = table[a * 16 + l];
}

// Straight-through backward: glogits = p (q - sum p q), q = gprompt . table; the table receives gprompt in the chosen
// row
__global__ void route_backward(const bf16* __restrict__ logits, const float* __restrict__ s,
                               const float* __restrict__ table, const int64_t* __restrict__ seed,
                               const int64_t* __restrict__ idx, const float* __restrict__ gprompt,
                               bf16* __restrict__ glogits, float* __restrict__ gtable, float* __restrict__ gs, int n,
                               int TK) {
  __shared__ float sh[WARPS][32];
  const int l = threadIdx.x & 31, r = threadIdx.x >> 5;
  float t[4][16], a[4] = {0, 0, 0, 0};
  UNROLL
  for (int k = 0; k < 4; k++)
    UNROLL
  for (int j = 0; j < 4; j++) {
    const float4 v = ((const float4*)table)[(l + 32 * k) * 4 + j];
    t[k][4 * j] = v.x;
    t[k][4 * j + 1] = v.y;
    t[k][4 * j + 2] = v.z;
    t[k][4 * j + 3] = v.w;
  }
  for (int q = 0; q < TK; q++) {
    const int i = (blockIdx.x * TK + q) * WARPS + r;
    if (i >= n) break;
    float g[4], z[4], v[16], y[4], m = -1e30f, u = 0.f, e = 0.f;
    gumbel_noise(g, seed, i, l);
    UNROLL
    for (int j = 0; j < 4; j++) {
      const float4 f = ((const float4*)gprompt)[(size_t)i * 4 + j];
      v[4 * j] = f.x;
      v[4 * j + 1] = f.y;
      v[4 * j + 2] = f.z;
      v[4 * j + 3] = f.w;
    }
    UNROLL
    for (int k = 0; k < 4; k++) {
      const int c = l + 32 * k;
      z[k] = to_float(logits[(size_t)i * 128 + c]) + s[c] + g[k];
      m = fmaxf(m, z[k]);
    }
    UNROLL
    for (int o = 16; o; o >>= 1)
      m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    UNROLL
    for (int k = 0; k < 4; k++) {
      z[k] = expf(z[k] - m);
      u += z[k];
      y[k] = 0.f;
      UNROLL
      for (int j = 0; j < 16; j++)
        y[k] += t[k][j] * v[j];
    }
    u = 1.f / warp_sum(u);
    UNROLL
    for (int k = 0; k < 4; k++) {
      z[k] *= u;
      e += z[k] * y[k];
    }
    e = warp_sum(e);
    UNROLL
    for (int k = 0; k < 4; k++) {
      const float f = z[k] * (y[k] - e);
      a[k] += f;
      glogits[(size_t)i * 128 + l + 32 * k] = to_bf16(f);
    }
    if (l < 16) atomicAdd(gtable + idx[i] * 16 + l, v[l]);
  }
  for (int k = 0; k < 4; k++) {
    __syncthreads();
    sh[r][l] = a[k];
    __syncthreads();
    if (r == 0) {
      float y = 0.f;
      for (int j = 0; j < WARPS; j++)
        y += sh[j][l];
      atomicAdd(gs + l + 32 * k, y);
    }
  }
}

// p (n, R + 32) in bf16 -> B (n, 16) and C (n, 16) in fp32; C in scan order, plus the prompt
__global__ void build_bc(const bf16* __restrict__ p, const int64_t* __restrict__ order,
                         const float* __restrict__ prompt, float* __restrict__ B, float* __restrict__ C, int n, int L,
                         int R) {
  const int i = blockIdx.x * 16 + (threadIdx.x >> 4), j = threadIdx.x & 15;
  if (i >= n) return;
  const size_t P = R + 32;
  B[(size_t)i * 16 + j] = to_float(p[i * P + R + j]);
  C[(size_t)i * 16 + j] = to_float(p[(i / L * L + order[i]) * P + R + 16 + j]) + prompt[(size_t)i * 16 + j];
}

__global__ void merge_gp(const bf16* __restrict__ g, const int64_t* __restrict__ order, const float* __restrict__ gB,
                         const float* __restrict__ gC, bf16* __restrict__ gp, int n, int L, int R) {
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5), j = threadIdx.x & 31;
  if (i >= n) return;
  const size_t P = R + 32;
  if (j < R) gp[i * P + j] = g[(size_t)i * R + j];
  if (j < 16) {
    gp[i * P + R + j] = to_bf16(gB[(size_t)i * 16 + j]);
    gp[(i / L * L + order[i]) * P + R + 16 + j] = to_bf16(gC[(size_t)i * 16 + j]);
  }
}

// Stable sort by route and its inverse, by counting: inv[i] = how many go before i.
constexpr int THREADS = 256, MAX_LEN = 1024;

__global__ void route_sort(const int64_t* __restrict__ r, int64_t* __restrict__ idx, int64_t* __restrict__ inv, int L) {
  __shared__ int k[MAX_LEN];
  const int b = blockIdx.y, i = blockIdx.x * THREADS + threadIdx.x;
  r += (size_t)b * L;
  for (int j = threadIdx.x; j < L; j += THREADS)
    k[j] = ((int)r[j] << 10) | j;
  __syncthreads();
  if (i >= L) return;
  const int m = k[i];
  int n = 0;
  for (int j = 0; j < L; j++)
    n += k[j] < m;
  inv[(size_t)b * L + i] = n;
  idx[(size_t)b * L + n] = i;
}

#define STREAM (cudaStream_t) stream
#define RETURN_STATUS return cudaGetLastError();

// Tokens per warp, so that everything fits in a single round of two blocks per SM
static int tokens_per_warp(int n) {
  static int sm = 0;
  if (!sm) {
    int q;
    cudaGetDevice(&q);
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, q);
  }
  return max(4, (n + WARPS * 2 * sm - 1) / (WARPS * 2 * sm));
}

template <int K>
static void launch_norm(const bf16* a, const float* sa, const float* b, const float* e, const float* s, const float* w,
                        const float* bi, float* t, bf16* y, int n, int C, void* stream) {
  const int g = (n + WARPS - 1) / WARPS;
#define L_(A, E, Y) norm_forward<K, A, E, Y><<<g, 32 * WARPS, 0, STREAM>>>(a, sa, b, e, s, w, bi, t, y, n, C)
  if (a) {
    if (e) {
      if (y)
        L_(1, 1, 1);
      else
        L_(1, 1, 0);
    } else {
      if (y)
        L_(1, 0, 1);
      else
        L_(1, 0, 0);
    }
  } else
    L_(0, 0, 1);
}

#undef L_

extern "C" int tso_norm_forward(const void* a, const float* sa, const float* b, const float* e, const float* s,
                                const float* w, const float* bi, float* t, void* y, int n, int C, void* stream) {
  if (C <= 192)
    launch_norm<6>((const bf16*)a, sa, b, e, s, w, bi, t, (bf16*)y, n, C, stream);
  else if (C <= 352)
    launch_norm<11>((const bf16*)a, sa, b, e, s, w, bi, t, (bf16*)y, n, C, stream);
  else
    return -1;
  RETURN_STATUS
}

extern "C" int tso_norm_backward(const bf16* g1, const bf16* g2, const float* x, const float* w, const float* P,
                                 const float* Q, const float* s, float* G, bf16* g16, float* gw, float* gb, float* gs,
                                 float* ge, int n, int C, void* stream) {
  const int TK = tokens_per_warp(n), g = (n + WARPS * TK - 1) / (WARPS * TK);
#define L_(K, N, D, PP, QQ) \
  norm_backward<K, N, D, PP, QQ><<<g, 32 * WARPS, 0, STREAM>>>(g1, g2, x, w, P, Q, s, G, g16, gw, gb, gs, ge, n, C, TK)
  if (C > 192) {
    if (C > 352 || P || g2) return -1;
    L_(11, 1, 0, 0, 0);
  } else if (!g1) {
    if (!P || Q) return -1;
    L_(6, 0, 0, 1, 0);
  } else if (!P || (g2 && !Q))
    return -1;
  else if (g2)
    L_(6, 1, 1, 1, 1);
  else if (Q)
    L_(6, 1, 0, 1, 1);
  else
    L_(6, 1, 0, 1, 0);
  RETURN_STATUS
}

extern "C" int tso_column_sums(const bf16* g, float* gs, int n, int C, void* stream) {
  column_sums<<<dim3((n + 64 * WARPS - 1) / (64 * WARPS), (C + 31) / 32), 32 * WARPS, 0, STREAM>>>(g, gs, n, C);
  RETURN_STATUS
}

extern "C" int tso_conv_forward(const bf16* a, const float* b, const float* p, const float* s, bf16* u, bf16* d, int K,
                                int ffn, int B, int W, int C, void* stream) {
  dim3 g((C + 31) / 32, B);
  if (K == 5 && ffn)
    conv_forward<5, true><<<g, 32 * ROWS, 0, STREAM>>>(a, b, p, s, u, d, W, C);
  else if (K == 3 && !ffn)
    conv_forward<3, false><<<g, 32 * ROWS, 0, STREAM>>>(a, b, p, s, u, d, W, C);
  else
    return -1;
  RETURN_STATUS
}

extern "C" int tso_conv_backward(const bf16* g1, const bf16* g2, const bf16* a, const float* b, const bf16* d,
                                 const float* p, bf16* gx, float* gp, float* gs, float* gb, int K, int ffn, int B,
                                 int W, int C, void* stream) {
  dim3 g((C + 31) / 32, B);
  if (K == 5 && ffn)
    conv_backward<5, true><<<g, 32 * ROWS, 0, STREAM>>>(g1, g2, a, b, d, p, gx, gp, gs, gb, W, C);
  else if (K == 3 && !ffn)
    conv_backward<3, false><<<g, 32 * ROWS, 0, STREAM>>>(g1, g2, a, b, d, p, gx, gp, gs, gb, W, C);
  else
    return -1;
  RETURN_STATUS
}

extern "C" int tso_route_forward(const bf16* logits, const float* s, const float* table, const int64_t* seed,
                                 int64_t* idx, float* prompt, int n, void* stream) {
  route_forward<<<(n + WARPS - 1) / WARPS, 32 * WARPS, 0, STREAM>>>(logits, s, table, seed, idx, prompt, n);
  RETURN_STATUS
}

extern "C" int tso_route_backward(const bf16* logits, const float* s, const float* table, const int64_t* seed,
                                  const int64_t* idx, const float* gprompt, bf16* glogits, float* gtable, float* gs,
                                  int n, void* stream) {
  const int TK = tokens_per_warp(n);
  route_backward<<<(n + TK * WARPS - 1) / (TK * WARPS), 32 * WARPS, 0, STREAM>>>(logits, s, table, seed, idx, gprompt,
                                                                                 glogits, gtable, gs, n, TK);
  RETURN_STATUS
}

extern "C" int tso_build_bc(const bf16* p, const int64_t* order, const float* prompt, float* B, float* C, int n, int L,
                            int R, void* stream) {
  build_bc<<<(n + 15) / 16, 256, 0, STREAM>>>(p, order, prompt, B, C, n, L, R);
  RETURN_STATUS
}

extern "C" int tso_merge_gp(const bf16* g, const int64_t* order, const float* gB, const float* gC, bf16* gp, int n,
                            int L, int R, void* stream) {
  if (R > 32) return -1;
  merge_gp<<<(n + 7) / 8, 256, 0, STREAM>>>(g, order, gB, gC, gp, n, L, R);
  RETURN_STATUS
}

extern "C" int tso_route_sort(const void* r, void* idx, void* inv, int B, int L, void* stream) {
  if (L > MAX_LEN) return -1;
  route_sort<<<dim3((L + THREADS - 1) / THREADS, B), THREADS, 0, STREAM>>>((const int64_t*)r, (int64_t*)idx,
                                                                           (int64_t*)inv, L);
  RETURN_STATUS
}
