// SPDX-License-Identifier: Apache-2.0
// Mamba selective scan (real, 16 states), forward and backward. Inputs are laid out as (batch, step, channel) and are
// visited in the order given by `order`, so nothing has to be permuted or gathered beforehand:
//   p = order[l];  dt = softplus(delta[p] + bias);  x_l = exp(dt A) x_{l-1} + dt B[p] u[p];  y[p] = sum_n C[l] x_l + D
//   u[p]
// (C already comes in scan order.)
//
// Each thread carries 1 channel x 4 states; a warp, 8 channels x 4 groups; a block, 24 channels. Time advances in
// segments of 8 steps: the forward pass saves the state at the start of each segment and the backward pass recomputes
// only that segment. Sums over channels (gradients of B and C) are reduced inside the block.
//
// What helped most: issuing index loads two segments ahead and data loads one segment ahead, and capping registers at
// 200 so that 3 blocks fit per SM (see -maxrregcount in the Makefile).
//
// E is float or bf16 (u, delta and their gradients). Any batch size, length and number of channels; exactly 16 states.

#include <cuda_runtime.h>
constexpr int WARPS = 3, N = 16, T = 8, S = 4, K = 8, G = 4, P = T / G, Q = T / K, CHANNELS = WARPS * K,
              THREADS = WARPS * 32;  // P: steps owned by each group, Q: by each channel when reducing
constexpr float LOG2E = 1.4426950408889634f;

struct bf16 {
  unsigned short v;
};

__device__ __forceinline__ float load(float x) {
  return x;
}

__device__ __forceinline__ float load(bf16 x) {
  return __uint_as_float((unsigned)x.v << 16);
}

__device__ __forceinline__ void store(float x, float& o) {
  o = x;
}

__device__ __forceinline__ void store(float x, bf16& o) {
  unsigned b = __float_as_uint(x);
  o.v = (unsigned short)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float softplus(float x) {
  return x <= 20.f ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float from_thread(float v, int h) {
  return __shfl_sync(0xFFFFFFFFu, v, h);
}

// Split and add: turns v[2H] into v[H], the half owned by this thread, added to the one of its partner (thread ^ X).
template <int H, int X>
__device__ __forceinline__ void fold_half(float* v, bool upper) {
#pragma unroll
  for (int i = 0; i < H; i++) {
    float s = upper ? v[i] : v[i + H], q = upper ? v[i + H] : v[i];
    v[i] = q + __shfl_xor_sync(0xFFFFFFFFu, s, X);
  }
}

template <bool ORDERED>
__device__ __forceinline__ int row(const long long* o, int l) {
  return ORDERED ? (int)o[l] : l;
}

// Look-ahead loads: indices are requested two segments ahead and data one segment ahead, so memory is never waited for.
// Row -1 is out of range and reads as 0.
constexpr int R =
    (2 * T * G + THREADS - 1) / THREADS;  // rows of B and C (4 states each) loaded by every thread per segment

template <bool ORDERED>
__device__ __forceinline__ void fetch_steps(int (&p)[P], const long long* order, int c, int g, bool valid, int L) {
#pragma unroll
  for (int i = 0; i < P; i++) {
    const int l = c * T + g * P + i;
    p[i] = valid && c >= 0 && l < L ? row<ORDERED>(order, l) : -1;
  }
}

template <bool ORDERED>
__device__ __forceinline__ void fetch_steps_bc(int (&p)[R], const long long* order, int c, int L) {
#pragma unroll
  for (int r = 0; r < R; r++) {
    const int t = threadIdx.x + r * THREADS, l = c * T + ((t >> 2) & (T - 1));
    p[r] = t < 2 * T * G && c >= 0 && l < L ? (t >= T * G ? l : row<ORDERED>(order, l)) : -1;
  }
}

__device__ __forceinline__ void fetch_bc(float4 (&q)[R], const int (&p)[R], const float* B, const float* C) {
#pragma unroll
  for (int r = 0; r < R; r++) {
    const int t = threadIdx.x + r * THREADS;
    q[r] = p[r] >= 0 ? *(const float4*)((t >= T * G ? C : B) + (size_t)p[r] * N + (t & 3) * 4)
                     : make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

__device__ __forceinline__ void share_bc(float4 (*o)[T][G], const float4 (&q)[R]) {
#pragma unroll
  for (int r = 0; r < R; r++) {
    const int t = threadIdx.x + r * THREADS;
    if (t < 2 * T * G) o[t / (T * G)][(t >> 2) & (T - 1)][t & 3] = q[r];
  }
}

template <int M, typename V>
__device__ __forceinline__ void fetch(float (&q)[M], const int (&p)[M], const V* f, int D) {
#pragma unroll
  for (int i = 0; i < M; i++)
    q[i] = p[i] >= 0 ? load(f[(size_t)p[i] * D]) : 0.f;
}

template <int M, typename V>
__device__ __forceinline__ void copy(V (&a)[M], const V (&b)[M]) {
#pragma unroll
  for (int i = 0; i < M; i++)
    a[i] = b[i];
}

#define AT(v, j) (((const float*)&(v))[j])

template <typename E, bool SAVE, bool ORDERED>
__global__ void scan_forward(const E* __restrict__ u, const E* __restrict__ dl, const float* __restrict__ A,
                             const float* __restrict__ B, const float* __restrict__ C, const float* __restrict__ Ds,
                             const float* __restrict__ bias, const long long* __restrict__ order, float* __restrict__ y,
                             float4* __restrict__ ck, int D, int L) {
  __shared__ __align__(16) float4 bc[2][2][T][G];
  const int h = threadIdx.x & 31, g = h >> 3, k = h & 7, b = blockIdx.y,
            d = blockIdx.x * CHANNELS + (threadIdx.x >> 5) * K + k, NC = (L + T - 1) / T;
  const bool valid = d < D;
  const size_t o = (size_t)b * L * D + d;
  u += o;
  dl += o;
  y += o;
  B += (size_t)b * L * N;
  C += (size_t)b * L * N;
  order += (size_t)b * L;
  ck += ((size_t)b * NC * D + d) * G + g;
  float a[S], x[S], sd = 0.f, dd = 0.f;
  if (valid) {
    sd = bias[d];
    dd = Ds[d];
  }
#pragma unroll
  for (int j = 0; j < S; j++) {
    a[j] = valid ? A[d * N + g * S + j] * LOG2E : 0.f;
    x[j] = 0.f;
  }
  int p[P], p1[P], p2[P], b1[R], b2[R], b3[R];
  float4 qb[R];
  float ul[P], u1[P], q0[P], q1[P];
  fetch_steps<ORDERED>(p1, order, 0, g, valid, L);
  fetch_steps<ORDERED>(p2, order, 1, g, valid, L);
  fetch_steps_bc<ORDERED>(b1, order, 0, L);
  fetch_steps_bc<ORDERED>(b2, order, 1, L);
  fetch_steps_bc<ORDERED>(b3, order, 2, L);
  fetch(u1, p1, u, D);
  fetch(q1, p1, dl, D);
  fetch_bc(qb, b1, B, C);
  share_bc(bc[0], qb);
  fetch_bc(qb, b2, B, C);
  for (int c = 0; c < NC; c++) {
    __syncthreads();
    share_bc(bc[(c + 1) & 1], qb);
    fetch_bc(qb, b3, B, C);
    fetch_steps_bc<ORDERED>(b3, order, c + 3, L);
    copy(p, p1);
    copy(ul, u1);
    copy(q0, q1);
    copy(p1, p2);
    fetch(u1, p1, u, D);
    fetch(q1, p1, dl, D);
    fetch_steps<ORDERED>(p2, order, c + 2, g, valid, L);
    if (SAVE && valid) ck[(size_t)c * D * G] = make_float4(x[0], x[1], x[2], x[3]);
    float dt[P], du[P], v[T];
#pragma unroll
    for (int i = 0; i < P; i++) {
      dt[i] = softplus(q0[i] + sd);
      du[i] = ul[i] * dt[i];
    }
    const float4(*bB)[G] = bc[c & 1][0], (*bC)[G] = bc[c & 1][1];
#pragma unroll
    for (int l = 0; l < T; l++) {
      const float t = from_thread(dt[l % P], (l / P) * 8 + k), w = from_thread(du[l % P], (l / P) * 8 + k);
      const float4 bb = bB[l][g], cc = bC[l][g];
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < S; j++) {
        x[j] = exp2f(t * a[j]) * x[j] + AT(bb, j) * w;
        s += AT(cc, j) * x[j];
      }
      v[l] = s;
    }
    fold_half<T / 2, 16>(v, g & 2);
    fold_half<T / 4, 8>(v, g & 1);
#pragma unroll
    for (int i = 0; i < P; i++)
      if (p[i] >= 0) y[(size_t)p[i] * D] = v[i] + dd * ul[i];
  }
}

template <typename E, bool ORDERED>
__global__ void scan_backward(const E* __restrict__ u, const E* __restrict__ dl, const float* __restrict__ A,
                              const float* __restrict__ B, const float* __restrict__ C, const float* __restrict__ Ds,
                              const float* __restrict__ bias, const long long* __restrict__ order,
                              const float* __restrict__ gy, const float4* __restrict__ ck, E* __restrict__ gu,
                              E* __restrict__ gd, float* __restrict__ gA, float* __restrict__ gB,
                              float* __restrict__ gC, float* __restrict__ gD, float* __restrict__ gbias, int D, int L) {
  __shared__ __align__(16) float4 sh[WARPS][2][T][G], bc[2][T][G];
  const int w = threadIdx.x >> 5, h = threadIdx.x & 31, g = h >> 3, k = h & 7, b = blockIdx.y,
            d = blockIdx.x * CHANNELS + w * K + k, NC = (L + T - 1) / T;
  const bool valid = d < D;
  const size_t o = (size_t)b * L * D + d, obc = (size_t)b * L * N;
  u += o;
  dl += o;
  gy += o;
  gu += o;
  gd += o;
  B += obc;
  C += obc;
  gB += obc;
  gC += obc;
  order += (size_t)b * L;
  ck += ((size_t)b * NC * D + d) * G + g;
  float a_ln[S], a[S], carry[S], sA[S], sd = 0.f, dd = 0.f, sD = 0.f, sS = 0.f;
  if (valid) {
    sd = bias[d];
    dd = Ds[d];
  }
#pragma unroll
  for (int j = 0; j < S; j++) {
    a_ln[j] = valid ? A[d * N + g * S + j] : 0.f;
    a[j] = a_ln[j] * LOG2E;
    carry[j] = sA[j] = 0.f;
  }
  int p[P], p1[P], p2[P], b0[R], b1[R], b2[R];
  float4 qb[R], k0, k1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float ul[P], u1[P], q0[P], q1[P], gl[P], g1[P];
  fetch_steps<ORDERED>(p1, order, NC - 1, g, valid, L);
  fetch_steps<ORDERED>(p2, order, NC - 2, g, valid, L);
  fetch_steps_bc<ORDERED>(b1, order, NC - 1, L);
  fetch_steps_bc<ORDERED>(b2, order, NC - 2, L);
  fetch(u1, p1, u, D);
  fetch(q1, p1, dl, D);
  fetch(g1, p1, gy, D);
  fetch_bc(qb, b1, B, C);
  if (valid) k1 = ck[(size_t)(NC - 1) * D * G];
  for (int c = NC - 1; c >= 0; c--) {
    share_bc(bc, qb);
    __syncthreads();
    copy(p, p1);
    copy(ul, u1);
    copy(q0, q1);
    copy(gl, g1);
    copy(b0, b1);
    k0 = k1;
    copy(p1, p2);
    copy(b1, b2);
    fetch(u1, p1, u, D);
    fetch(q1, p1, dl, D);
    fetch(g1, p1, gy, D);
    fetch_bc(qb, b1, B, C);
    if (valid && c) k1 = ck[(size_t)(c - 1) * D * G];
    fetch_steps<ORDERED>(p2, order, c - 2, g, valid, L);
    fetch_steps_bc<ORDERED>(b2, order, c - 2, L);
    float dt[P], du[P], sg[P], x[T + 1][S], e[T][S], tt[T], uu[T], vu[T], vd[T], qB[S][T], qC[S][T];
    x[0][0] = k0.x;
    x[0][1] = k0.y;
    x[0][2] = k0.z;
    x[0][3] = k0.w;
#pragma unroll
    for (int i = 0; i < P; i++) {
      dt[i] = softplus(q0[i] + sd);
      sg[i] = 1.f - expf(-dt[i]);
      du[i] = ul[i] * dt[i];
    }
#pragma unroll
    for (int l = 0; l < T; l++) {
      const int q = (l / P) * 8 + k;
      tt[l] = from_thread(dt[l % P], q);
      uu[l] = from_thread(du[l % P], q);
      const float4 bb = bc[0][l][g];
#pragma unroll
      for (int j = 0; j < S; j++) {
        const float ee = e[l][j] = exp2f(tt[l] * a[j]);
        x[l + 1][j] = ee * x[l][j] + AT(bb, j) * uu[l];
      }
    }
#pragma unroll
    for (int l = T - 1; l >= 0; l--) {
      const float gg = from_thread(gl[l % P], (l / P) * 8 + k);
      const float4 bb = bc[0][l][g], cc = bc[1][l][g];
      float s1 = 0.f, s2 = 0.f;
#pragma unroll
      for (int j = 0; j < S; j++) {
        const float la = carry[j] + AT(cc, j) * gg, le = la * e[l][j], lx = le * x[l][j];
        qB[j][l] = la * uu[l];
        qC[j][l] = x[l + 1][j] * gg;
        s1 += la * AT(bb, j);
        s2 += lx * a_ln[j];
        sA[j] += lx * tt[l];
        carry[j] = le;
      }
      vu[l] = s1;
      vd[l] = s2;
    }
    fold_half<T / 2, 16>(vu, g & 2);
    fold_half<T / 4, 8>(vu, g & 1);
    fold_half<T / 2, 16>(vd, g & 2);
    fold_half<T / 4, 8>(vd, g & 1);
#pragma unroll
    for (int i = 0; i < P; i++) {
      const float q = (vd[i] + vu[i] * ul[i]) * sg[i];
      if (p[i] >= 0) {
        const size_t f = (size_t)p[i] * D;
        store(vu[i] * dt[i] + dd * gl[i], gu[f]);
        store(q, gd[f]);
      }
      sD += gl[i] * ul[i];
      sS += q;
    }
#pragma unroll
    for (int j = 0; j < S; j++) {
      fold_half<T / 2, 4>(qB[j], k & 4);
      fold_half<T / 4, 2>(qB[j], k & 2);
      fold_half<T / 8, 1>(qB[j], k & 1);
      fold_half<T / 2, 4>(qC[j], k & 4);
      fold_half<T / 4, 2>(qC[j], k & 2);
      fold_half<T / 8, 1>(qC[j], k & 1);
    }
#pragma unroll
    for (int i = 0; i < Q; i++) {
      sh[w][0][k * Q + i][g] = make_float4(qB[0][i], qB[1][i], qB[2][i], qB[3][i]);
      sh[w][1][k * Q + i][g] = make_float4(qC[0][i], qC[1][i], qC[2][i], qC[3][i]);
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; r++) {
      const int t = threadIdx.x + r * THREADS;
      if (b0[r] < 0) continue;
      const int is_c = t / (T * G), i = (t >> 2) & (T - 1), q = t & 3;
      float4 s = sh[0][is_c][i][q];
#pragma unroll
      for (int m = 1; m < WARPS; m++) {
        const float4 z = sh[m][is_c][i][q];
        s.x += z.x;
        s.y += z.y;
        s.z += z.z;
        s.w += z.w;
      }
      float* f = (is_c ? gC : gB) + (size_t)b0[r] * N + q * 4;
#if __CUDA_ARCH__ >= 900
      atomicAdd((float4*)f, s);
#else
      atomicAdd(f, s.x);
      atomicAdd(f + 1, s.y);
      atomicAdd(f + 2, s.z);
      atomicAdd(f + 3, s.w);
#endif
    }
  }
#pragma unroll
  for (int j = 0; j < S; j++)
    if (valid) atomicAdd(gA + d * N + g * S + j, sA[j]);
  sD += __shfl_xor_sync(~0u, sD, 8);
  sD += __shfl_xor_sync(~0u, sD, 16);
  sS += __shfl_xor_sync(~0u, sS, 8);
  sS += __shfl_xor_sync(~0u, sS, 16);
  if (g == 0 && valid) {
    atomicAdd(gD + d, sD);
    atomicAdd(gbias + d, sS);
  }
}

template <typename E>
static void launch_forward(const void* u, const void* dl, const float* A, const float* B, const float* C,
                           const float* Ds, const float* s, const long long* order, float* y, float* ck, int b, int D,
                           int L, cudaStream_t stream) {
  dim3 g((D + CHANNELS - 1) / CHANNELS, b);
  auto U = (const E*)u;
  auto Q = (const E*)dl;
  auto k = (float4*)ck;
  if (ck) {
    if (order)
      scan_forward<E, true, true><<<g, THREADS, 0, stream>>>(U, Q, A, B, C, Ds, s, order, y, k, D, L);
    else
      scan_forward<E, true, false><<<g, THREADS, 0, stream>>>(U, Q, A, B, C, Ds, s, order, y, k, D, L);
  } else {
    if (order)
      scan_forward<E, false, true><<<g, THREADS, 0, stream>>>(U, Q, A, B, C, Ds, s, order, y, k, D, L);
    else
      scan_forward<E, false, false><<<g, THREADS, 0, stream>>>(U, Q, A, B, C, Ds, s, order, y, k, D, L);
  }
}

template <typename E>
static void launch_backward(const void* u, const void* dl, const float* A, const float* B, const float* C,
                            const float* Ds, const float* s, const long long* order, const float* g, const float* ck,
                            void* gu, void* gd, float* gA, float* gB, float* gC, float* gD, float* gbias, int b, int D,
                            int L, cudaStream_t stream) {
  dim3 q((D + CHANNELS - 1) / CHANNELS, b);
  if (order)
    scan_backward<E, true><<<q, THREADS, 0, stream>>>((const E*)u, (const E*)dl, A, B, C, Ds, s, order, g,
                                                      (const float4*)ck, (E*)gu, (E*)gd, gA, gB, gC, gD, gbias, D, L);
  else
    scan_backward<E, false><<<q, THREADS, 0, stream>>>((const E*)u, (const E*)dl, A, B, C, Ds, s, order, g,
                                                       (const float4*)ck, (E*)gu, (E*)gd, gA, gB, gC, gD, gbias, D, L);
}

extern "C" int tso_scan_forward(const void* u, const void* dl, const float* A, const float* B, const float* C,
                                const float* Ds, const float* s, const long long* order, float* y, float* ck,
                                int is_bf16, int b, int D, int L, void* stream) {
  if (is_bf16)
    launch_forward<bf16>(u, dl, A, B, C, Ds, s, order, y, ck, b, D, L, (cudaStream_t)stream);
  else
    launch_forward<float>(u, dl, A, B, C, Ds, s, order, y, ck, b, D, L, (cudaStream_t)stream);
  return cudaGetLastError();
}

extern "C" int tso_scan_backward(const void* u, const void* dl, const float* A, const float* B, const float* C,
                                 const float* Ds, const float* s, const long long* order, const float* g,
                                 const float* ck, void* gu, void* gd, float* gA, float* gB, float* gC, float* gD,
                                 float* gbias, int is_bf16, int b, int D, int L, void* stream) {
  if (is_bf16)
    launch_backward<bf16>(u, dl, A, B, C, Ds, s, order, g, ck, gu, gd, gA, gB, gC, gD, gbias, b, D, L,
                          (cudaStream_t)stream);
  else
    launch_backward<float>(u, dl, A, B, C, Ds, s, order, g, ck, gu, gd, gA, gB, gC, gD, gbias, b, D, L,
                           (cudaStream_t)stream);
  return cudaGetLastError();
}

extern "C" int tso_scan_segment() {
  return T;
}
