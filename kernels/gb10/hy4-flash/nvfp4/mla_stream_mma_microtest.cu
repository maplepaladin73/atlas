// SPDX-License-Identifier: AGPL-3.0-only
// Standalone numerical parity + GPU latency microbenchmark for P1.1:
//   hy4_mla_batch_partial_mma (21.9 KB smem, 4 CTAs/SM, split-P hi+lo)
// vs:
//   1. hy4_mla_batch_partial (scalar FP32 reference)
//   2. hy4_mla_batch_partial_mma_legacy (100.5 KB smem, 1 CTA/SM, single-P bf16)
//   3. hy4_mla_batch_partial_mma_regstream (13.3 KB smem, 4 CTAs/SM, pure L2 reg-stream GEMM2 + split-P)
//
// Compile & run on GB10 (spark75):
//   nvcc -O3 --fmad=false -gencode arch=compute_120a,code=sm_120a \
//     kernels/gb10/hy4-flash/nvfp4/mla_stream_mma_microtest.cu -o /tmp/mla_stream_mma_microtest
//   /tmp/mla_stream_mma_microtest

#include "hy4_mla.cu"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x)                                                                      \
    do {                                                                           \
        cudaError_t e_ = (x);                                                      \
        if (e_ != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,          \
                    cudaGetErrorString(e_));                                       \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

// ---- Legacy 100,544-byte single-P MMA kernel (origin/main baseline) ----
#define LEGACY_OFF_ROWS 0
#define LEGACY_OFF_MAXD (LEGACY_OFF_ROWS + MLM_KEYS * 4)
#define LEGACY_OFF_S (LEGACY_OFF_MAXD + MLM_HEADS * 3 * 4)
#define LEGACY_OFF_PT (LEGACY_OFF_S + MLM_KCH * MLM_HEADS * 4)
#define LEGACY_OFF_Q (LEGACY_OFF_PT + MLM_HEADS * MLM_PP * 2)
#define LEGACY_OFF_K (LEGACY_OFF_Q + MLM_HEADS * MLM_KP * 2)
#define LEGACY_SMEM_BYTES (LEGACY_OFF_K + MLM_KCH * MLM_KP * 2)

extern "C" __global__ void hy4_mla_batch_partial_mma_legacy(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ cache,
    const unsigned* __restrict__ table,
    const int* __restrict__ indices,
    float* __restrict__ partials,
    unsigned position,
    unsigned page_size,
    unsigned columns,
    unsigned window,
    unsigned count,
    unsigned splits,
    unsigned heads,
    unsigned index_stride) {
    extern __shared__ unsigned char smem[];
    int* srows = (int*)(smem + LEGACY_OFF_ROWS);
    float* sMaxD = (float*)(smem + LEGACY_OFF_MAXD);
    float* sS = (float*)(smem + LEGACY_OFF_S);
    __nv_bfloat16* sPt = (__nv_bfloat16*)(smem + LEGACY_OFF_PT);
    __nv_bfloat16* sQ = (__nv_bfloat16*)(smem + LEGACY_OFF_Q);
    __nv_bfloat16* sK = (__nv_bfloat16*)(smem + LEGACY_OFF_K);

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31;
    const unsigned row = blockIdx.y;
    const unsigned part = blockIdx.x;
    const unsigned h0 = blockIdx.z * MLM_HEADS;
    const unsigned hn = min(MLM_HEADS, heads > h0 ? heads - h0 : 0);
    if (hn == 0) return;
    const unsigned first = part * MLM_KEYS;
    const unsigned gid = lane >> 2;
    const unsigned t4 = lane & 3;

    unsigned pos = position + row;
    unsigned row_count = window
        ? min(pos + 1, window)
        : min(pos / 4, index_stride / 4 - 1) * 4 + pos % 4 + 1;
    unsigned begin = window && pos + 1 > window ? pos + 1 - window : 0;
    for (unsigned i = tid; i < MLM_KEYS; i += blockDim.x) {
        unsigned at = first + i;
        int phys = -1;
        if (at < row_count) {
            int logical = indices ? indices[row * index_stride + at]
                                  : (int)(begin + at);
            if (logical >= 0 && (unsigned)logical <= pos &&
                (unsigned)logical >= begin) {
                unsigned page = (unsigned)logical / page_size;
                unsigned pcol = window ? page % columns : page;
                phys = (int)(table[pcol] * page_size +
                             (unsigned)logical % page_size);
            }
        }
        srows[i] = phys;
    }
    __syncthreads();

    const __nv_bfloat16* qbase = q + ((size_t)row * heads + h0) * 576;
    for (unsigned i = tid; i < MLM_HEADS * (MLM_SCORE_DIMS / 8);
         i += blockDim.x) {
        unsigned h = i / (MLM_SCORE_DIMS / 8);
        unsigned seg = i % (MLM_SCORE_DIMS / 8);
        mlm_cp16(sQ + h * MLM_KP + seg * 8,
                 h < hn ? qbase + h * 576 + seg * 8 : qbase,
                 h < hn);
    }
    mlm_commit();
    mlm_wait0();
    __syncthreads();

    float acc[8][4];
    memset(acc, 0, sizeof(acc));

    const unsigned mt = warp & 3;
    const unsigned ht = warp >> 2;
    const unsigned n0 = warp * 64;
    const unsigned ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const unsigned ac4 = (lane >> 4) * 8;
    const unsigned br = lane & 7;
    const unsigned bc2 = ((lane >> 3) & 1) * 8;

    for (unsigned chunk = 0; chunk < 2; ++chunk) {
        for (unsigned i = tid; i < MLM_KCH * (MLM_SCORE_DIMS / 8);
             i += blockDim.x) {
            unsigned k = i / (MLM_SCORE_DIMS / 8);
            unsigned seg = i % (MLM_SCORE_DIMS / 8);
            int phys = srows[chunk * MLM_KCH + k];
            mlm_cp16(sK + k * MLM_KP + seg * 8,
                     phys >= 0 ? cache + (size_t)phys * 576 + seg * 8
                               : cache,
                     phys >= 0);
        }
        mlm_commit();
        mlm_wait0();
        __syncthreads();

        {
            float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
            for (unsigned ks = 0; ks < MLM_SCORE_DIMS; ks += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                mlm_ldx4(a0, a1, a2, a3,
                         sK + (mt * 16 + ar) * MLM_KP + ks + ac4);
                mlm_ldx2(b0, b1,
                         sQ + (ht * 8 + br) * MLM_KP + ks + bc2);
                mlm_mma(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            unsigned key_base = chunk * MLM_KCH + mt * 16;
            unsigned head_base = ht * 8;
            int k0 = srows[key_base + gid], k1 = srows[key_base + gid + 8];
            float neg = -INFINITY;
            sS[(mt * 16 + gid) * MLM_HEADS + head_base + t4 * 2] =
                (k0 >= 0 && head_base + t4 * 2 < hn) ? c0 * 0.0625f : neg;
            sS[(mt * 16 + gid) * MLM_HEADS + head_base + t4 * 2 + 1] =
                (k0 >= 0 && head_base + t4 * 2 + 1 < hn) ? c1 * 0.0625f : neg;
            sS[(mt * 16 + gid + 8) * MLM_HEADS + head_base + t4 * 2] =
                (k1 >= 0 && head_base + t4 * 2 < hn) ? c2 * 0.0625f : neg;
            sS[(mt * 16 + gid + 8) * MLM_HEADS + head_base + t4 * 2 + 1] =
                (k1 >= 0 && head_base + t4 * 2 + 1 < hn) ? c3 * 0.0625f : neg;
        }
        __syncthreads();

        {
            unsigned h = warp * 2 + (lane >> 4);
            unsigned kc = lane & 15;
            float sc[4];
            float mx = -INFINITY;
            bool hv = h < hn;
            for (unsigned j = 0; j < 4; ++j) {
                sc[j] = hv ? sS[(kc * 4 + j) * MLM_HEADS + h] : -INFINITY;
                mx = fmaxf(mx, sc[j]);
            }
            for (unsigned s = 1; s < 16; s <<= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
            float mold = hv ? sMaxD[h * 3] : -INFINITY;
            if (chunk == 0) mold = -INFINITY;
            float mnew = fmaxf(mold, mx);
            float den = 0.f;
            for (unsigned j = 0; j < 4; ++j) {
                float e = sc[j] == -INFINITY ? 0.f : __expf(sc[j] - mnew);
                sc[j] = e;
                den += e;
            }
            for (unsigned s = 1; s < 16; s <<= 1)
                den += __shfl_xor_sync(0xffffffffu, den, s);
            float scale = mold == -INFINITY ? 0.f : __expf(mold - mnew);
            if (hv) {
                for (unsigned j = 0; j < 4; ++j)
                    sPt[h * MLM_PP + kc * 4 + j] = __float2bfloat16_rn(sc[j]);
                if (kc == 0) {
                    sMaxD[h * 3] = mnew;
                    sMaxD[h * 3 + 1] =
                        (chunk == 0 ? 0.f : sMaxD[h * 3 + 1] * scale) + den;
                    sMaxD[h * 3 + 2] = scale;
                }
            }
        }
        __syncthreads();

        {
            float s0 = sMaxD[gid * 3 + 2];
            float s1 = sMaxD[(gid + 8) * 3 + 2];
            for (unsigned nt = 0; nt < 8; ++nt) {
                acc[nt][0] *= s0; acc[nt][1] *= s0;
                acc[nt][2] *= s1; acc[nt][3] *= s1;
            }
            for (unsigned ks = 0; ks < MLM_KCH; ks += 16) {
                unsigned a0, a1, a2, a3;
                mlm_ldx4(a0, a1, a2, a3,
                         sPt + ar * MLM_PP + ks + ac4);
                for (unsigned nt = 0; nt < 8; ++nt) {
                    unsigned b0, b1;
                    unsigned kr = ks + (lane & 15);
                    unsigned nc = n0 + nt * 8 + (lane >> 4) * 8;
                    mlm_ldx2t(b0, b1, sK + kr * MLM_KP + nc);
                    mlm_mma(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    float* out = partials + (((size_t)row * heads + h0) * splits + part) * 514;
    for (unsigned nt = 0; nt < 8; ++nt) {
        unsigned ncol = n0 + nt * 8 + t4 * 2;
        unsigned m0 = gid, m1 = gid + 8;
        if (m0 < hn) {
            out[m0 * splits * 514 + ncol] = acc[nt][0];
            out[m0 * splits * 514 + ncol + 1] = acc[nt][1];
        }
        if (m1 < hn) {
            out[m1 * splits * 514 + ncol] = acc[nt][2];
            out[m1 * splits * 514 + ncol + 1] = acc[nt][3];
        }
    }
    if (tid < hn) {
        out[tid * splits * 514 + 512] = sMaxD[tid * 3];
        out[tid * splits * 514 + 513] = sMaxD[tid * 3 + 1];
    }
}

// ---- Variant B: Pure register-streamed GEMM1 + GEMM2 (19,328 B smem, 4 CTAs/SM) ----
#define REGSTREAM_SMEM_BYTES (MLM_OFF_UNION + MLM_HEADS * MLM_KP * 2)

extern "C" __global__ void __launch_bounds__(256, 4) hy4_mla_batch_partial_mma_regstream(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ cache,
    const unsigned* __restrict__ table,
    const int* __restrict__ indices,
    float* __restrict__ partials,
    unsigned position,
    unsigned page_size,
    unsigned columns,
    unsigned window,
    unsigned count,
    unsigned splits,
    unsigned heads,
    unsigned index_stride) {
    extern __shared__ unsigned char smem[];
    int* srows = (int*)(smem + MLM_OFF_ROWS);
    float* sMaxD = (float*)(smem + MLM_OFF_MAXD);
    __nv_bfloat16* sQ = (__nv_bfloat16*)(smem + MLM_OFF_Q);
    float* sS = (float*)(smem + MLM_OFF_S);
    __nv_bfloat16* sPt_hi = (__nv_bfloat16*)(smem + MLM_OFF_PT_HI);
    __nv_bfloat16* sPt_lo = (__nv_bfloat16*)(smem + MLM_OFF_PT_LO);

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31;
    const unsigned row = blockIdx.y;
    const unsigned part = blockIdx.x;
    const unsigned h0 = blockIdx.z * MLM_HEADS;
    const unsigned hn = min(MLM_HEADS, heads > h0 ? heads - h0 : 0);
    if (hn == 0) return;
    const unsigned first = part * MLM_KEYS;
    const unsigned gid = lane >> 2;
    const unsigned t4 = lane & 3;

    unsigned pos = position + row;
    unsigned row_count = window
        ? min(pos + 1, window)
        : min(pos / 4, index_stride / 4 - 1) * 4 + pos % 4 + 1;
    if (first >= row_count) {
        float* out = partials + (((size_t)row * heads + h0) * splits + part) * 514;
        for (unsigned h = 0; h < hn; ++h) {
            for (unsigned d = tid; d < MLM_DIMS; d += blockDim.x) {
                out[h * splits * 514 + d] = 0.f;
            }
        }
        if (tid < hn) {
            out[tid * splits * 514 + 512] = -INFINITY;
            out[tid * splits * 514 + 513] = 0.f;
        }
        return;
    }

    unsigned begin = window && pos + 1 > window ? pos + 1 - window : 0;
    for (unsigned i = tid; i < MLM_KEYS; i += blockDim.x) {
        unsigned at = first + i;
        int phys = -1;
        if (at < row_count) {
            int logical = indices ? indices[row * index_stride + at]
                                  : (int)(begin + at);
            if (logical >= 0 && (unsigned)logical <= pos &&
                (unsigned)logical >= begin) {
                unsigned page = (unsigned)logical / page_size;
                unsigned pcol = window ? page % columns : page;
                phys = (int)(table[pcol] * page_size +
                             (unsigned)logical % page_size);
            }
        }
        srows[i] = phys;
    }

    const __nv_bfloat16* qbase = q + ((size_t)row * heads + h0) * 576;
    for (unsigned i = tid; i < MLM_HEADS * (MLM_SCORE_DIMS / 8);
         i += blockDim.x) {
        unsigned h = i / (MLM_SCORE_DIMS / 8);
        unsigned seg = i % (MLM_SCORE_DIMS / 8);
        mlm_cp16(sQ + h * MLM_KP + seg * 8,
                 h < hn ? qbase + h * 576 + seg * 8 : qbase,
                 h < hn);
    }
    mlm_commit();
    mlm_wait0();
    __syncthreads();

    const unsigned mt = warp & 3;
    const unsigned ht = warp >> 2;
    const unsigned n0 = warp * 64;
    const unsigned ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const unsigned ac4 = (lane >> 4) * 8;
    const unsigned br = lane & 7;
    const unsigned bc2 = ((lane >> 3) & 1) * 8;

    float c0[2] = {0.f, 0.f};
    float c1[2] = {0.f, 0.f};
    float c2[2] = {0.f, 0.f};
    float c3[2] = {0.f, 0.f};
    #pragma unroll
    for (unsigned chunk = 0; chunk < 2; ++chunk) {
        unsigned key_base = chunk * MLM_KCH + mt * 16;
        if (first + key_base < row_count) {
            int phys0 = srows[key_base + gid];
            int phys1 = srows[key_base + gid + 8];
            if (__any_sync(0xffffffffu, phys0 >= 0 || phys1 >= 0)) {
                const unsigned* kv0 = phys0 >= 0
                    ? (const unsigned*)(cache + (size_t)phys0 * 576)
                    : nullptr;
                const unsigned* kv1 = phys1 >= 0
                    ? (const unsigned*)(cache + (size_t)phys1 * 576)
                    : nullptr;
                #pragma unroll 4
                for (unsigned ks = 0; ks < MLM_SCORE_DIMS; ks += 16) {
                    unsigned u = (ks >> 1) + t4;
                    unsigned a0 = kv0 ? __ldg(&kv0[u]) : 0u;
                    unsigned a2 = kv0 ? __ldg(&kv0[u + 4]) : 0u;
                    unsigned a1 = kv1 ? __ldg(&kv1[u]) : 0u;
                    unsigned a3 = kv1 ? __ldg(&kv1[u + 4]) : 0u;
                    unsigned b0, b1;
                    mlm_ldx2(b0, b1, sQ + (ht * 8 + br) * MLM_KP + ks + bc2);
                    mlm_mma(c0[chunk], c1[chunk], c2[chunk], c3[chunk],
                            a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }
    __syncthreads();

    {
        unsigned head_base = ht * 8;
        float neg = -INFINITY;
        #pragma unroll
        for (unsigned chunk = 0; chunk < 2; ++chunk) {
            unsigned key_base = chunk * MLM_KCH + mt * 16;
            int k0 = srows[key_base + gid];
            int k1 = srows[key_base + gid + 8];
            sS[(key_base + gid) * MLM_HEADS + head_base + t4 * 2] =
                (k0 >= 0 && head_base + t4 * 2 < hn) ? c0[chunk] * 0.0625f : neg;
            sS[(key_base + gid) * MLM_HEADS + head_base + t4 * 2 + 1] =
                (k0 >= 0 && head_base + t4 * 2 + 1 < hn) ? c1[chunk] * 0.0625f : neg;
            sS[(key_base + gid + 8) * MLM_HEADS + head_base + t4 * 2] =
                (k1 >= 0 && head_base + t4 * 2 < hn) ? c2[chunk] * 0.0625f : neg;
            sS[(key_base + gid + 8) * MLM_HEADS + head_base + t4 * 2 + 1] =
                (k1 >= 0 && head_base + t4 * 2 + 1 < hn) ? c3[chunk] * 0.0625f : neg;
        }
    }
    __syncthreads();

    const unsigned h = warp * 2 + (lane >> 4);
    const unsigned kc = lane & 15;
    const bool hv = h < hn;
    float sc0[4], sc1[4];
    {
        float mx = -INFINITY;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            float v0 = hv ? sS[(kc * 4 + j) * MLM_HEADS + h] : -INFINITY;
            float v1 = hv ? sS[(MLM_KCH + kc * 4 + j) * MLM_HEADS + h] : -INFINITY;
            sc0[j] = v0;
            sc1[j] = v1;
            mx = fmaxf(mx, fmaxf(v0, v1));
        }
        #pragma unroll
        for (unsigned s = 1; s < 16; s <<= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
        float den = 0.f;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            float e0 = sc0[j] == -INFINITY ? 0.f : __expf(sc0[j] - mx);
            float e1 = sc1[j] == -INFINITY ? 0.f : __expf(sc1[j] - mx);
            sc0[j] = e0;
            sc1[j] = e1;
            den += e0 + e1;
        }
        #pragma unroll
        for (unsigned s = 1; s < 16; s <<= 1)
            den += __shfl_xor_sync(0xffffffffu, den, s);
        if (hv && kc == 0) {
            sMaxD[h * 2] = mx;
            sMaxD[h * 2 + 1] = den;
        }
    }
    __syncthreads();

    float acc[8][4];
    memset(acc, 0, sizeof(acc));
    const unsigned short* v_u16 = reinterpret_cast<const unsigned short*>(cache);

    for (unsigned chunk = 0; chunk < 2; ++chunk) {
        if (first + chunk * MLM_KCH >= row_count) break;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            float p = chunk == 0 ? sc0[j] : sc1[j];
            __nv_bfloat16 phi = __float2bfloat16_rn(p);
            __nv_bfloat16 plo = __float2bfloat16_rn(p - __bfloat162float(phi));
            sPt_hi[h * MLM_PP + kc * 4 + j] = phi;
            sPt_lo[h * MLM_PP + kc * 4 + j] = plo;
        }
        __syncthreads();

        for (unsigned ks = 0; ks < MLM_KCH; ks += MLM_KTILE) {
            if (first + chunk * MLM_KCH + ks >= row_count) break;
            unsigned a0, a1, a2, a3, l0, l1, l2, l3;
            mlm_ldx4(a0, a1, a2, a3, sPt_hi + ar * MLM_PP + ks + ac4);
            mlm_ldx4(l0, l1, l2, l3, sPt_lo + ar * MLM_PP + ks + ac4);
            int p0 = srows[chunk * MLM_KCH + ks + t4 * 2];
            int p1 = srows[chunk * MLM_KCH + ks + t4 * 2 + 1];
            int p2 = srows[chunk * MLM_KCH + ks + 8 + t4 * 2];
            int p3 = srows[chunk * MLM_KCH + ks + 8 + t4 * 2 + 1];
            const unsigned short* r0 = p0 >= 0 ? v_u16 + (size_t)p0 * 576 : nullptr;
            const unsigned short* r1 = p1 >= 0 ? v_u16 + (size_t)p1 * 576 : nullptr;
            const unsigned short* r2 = p2 >= 0 ? v_u16 + (size_t)p2 * 576 : nullptr;
            const unsigned short* r3 = p3 >= 0 ? v_u16 + (size_t)p3 * 576 : nullptr;
            #pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                unsigned vdim = n0 + nt * 8 + gid;
                unsigned b0 = (r0 ? (unsigned)__ldg(&r0[vdim]) : 0u) |
                              ((r1 ? (unsigned)__ldg(&r1[vdim]) : 0u) << 16);
                unsigned b1 = (r2 ? (unsigned)__ldg(&r2[vdim]) : 0u) |
                              ((r3 ? (unsigned)__ldg(&r3[vdim]) : 0u) << 16);
                mlm_mma(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a0, a1, a2, a3, b0, b1);
                mlm_mma(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        l0, l1, l2, l3, b0, b1);
            }
        }
        __syncthreads();
    }

    float* out = partials + (((size_t)row * heads + h0) * splits + part) * 514;
    #pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        unsigned ncol = n0 + nt * 8 + t4 * 2;
        unsigned m0 = gid, m1 = gid + 8;
        if (m0 < hn) {
            out[m0 * splits * 514 + ncol] = acc[nt][0];
            out[m0 * splits * 514 + ncol + 1] = acc[nt][1];
        }
        if (m1 < hn) {
            out[m1 * splits * 514 + ncol] = acc[nt][2];
            out[m1 * splits * 514 + ncol + 1] = acc[nt][3];
        }
    }
    if (tid < hn) {
        out[tid * splits * 514 + 512] = sMaxD[tid * 2];
        out[tid * splits * 514 + 513] = sMaxD[tid * 2 + 1];
    }
}

struct Metrics {
    double max_abs;
    double rel_l2;
};

static Metrics compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    double max_abs = 0.0, sum_sq_diff = 0.0, sum_sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float r = ref[i], g = got[i];
        if (std::isinf(r) && std::isinf(g) && (r < 0) == (g < 0)) continue;
        double d = std::fabs((double)r - (double)g);
        if (d > max_abs) max_abs = d;
        sum_sq_diff += d * d;
        sum_sq_ref += (double)r * (double)r;
    }
    return {max_abs, std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30))};
}

static Metrics compare_bf16(const std::vector<__nv_bfloat16>& ref,
                            const std::vector<__nv_bfloat16>& got) {
    double max_abs = 0.0, sum_sq_diff = 0.0, sum_sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = __bfloat162float(ref[i]);
        double g = __bfloat162float(got[i]);
        double d = std::fabs(r - g);
        if (d > max_abs) max_abs = d;
        sum_sq_diff += d * d;
        sum_sq_ref += r * r;
    }
    return {max_abs, std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30))};
}

static void run_case(const char* label,
                     unsigned rows,
                     unsigned heads,
                     unsigned page_size,
                     unsigned count,
                     unsigned window,
                     unsigned position,
                     bool do_bench) {
    const unsigned splits = (count + 127) / 128;
    const unsigned index_stride = 2048;
    const unsigned max_row_cache = 32768;
    const unsigned columns = 512;

    std::mt19937 rng(42);
    auto frand = [&] {
        return std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    };

    size_t qn = (size_t)rows * heads * 576;
    std::vector<__nv_bfloat16> hq(qn);
    for (size_t i = 0; i < qn; ++i) hq[i] = __float2bfloat16_rn(frand());

    size_t cn = (size_t)max_row_cache * 576;
    std::vector<__nv_bfloat16> hc(cn);
    for (size_t i = 0; i < cn; ++i) hc[i] = __float2bfloat16_rn(frand() * 0.35f);

    std::vector<unsigned> ht(columns);
    for (unsigned i = 0; i < columns; ++i) ht[i] = (i * 7 + 3) % (max_row_cache / page_size);

    std::vector<float> hsink(heads);
    for (unsigned h = 0; h < heads; ++h) hsink[h] = -3.0f + 0.25f * (float)h;

    __nv_bfloat16 *dq = nullptr, *dcache = nullptr;
    unsigned* dtable = nullptr;
    int* dindices = nullptr;
    float* dsink = nullptr;
    CK(cudaMalloc(&dq, qn * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dcache, cn * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dtable, columns * sizeof(unsigned)));
    CK(cudaMalloc(&dsink, heads * sizeof(float)));
    CK(cudaMemcpy(dq, hq.data(), qn * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dcache, hc.data(), cn * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtable, ht.data(), columns * sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsink, hsink.data(), heads * sizeof(float), cudaMemcpyHostToDevice));

    if (!window) {
        std::vector<int> hi((size_t)rows * index_stride, -1);
        for (unsigned r = 0; r < rows; ++r) {
            unsigned pos = position + r;
            unsigned cnt = (pos / 4 < index_stride / 4 - 1 ? pos / 4 : index_stride / 4 - 1) * 4 + pos % 4 + 1;
            for (unsigned i = 0; i < count && i < cnt; ++i) {
                hi[r * index_stride + i] = (int)((i * 11 + r * 17) % cnt);
            }
        }
        CK(cudaMalloc(&dindices, hi.size() * sizeof(int)));
        CK(cudaMemcpy(dindices, hi.data(), hi.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

    size_t pn = (size_t)rows * heads * splits * 514;
    size_t on = (size_t)rows * heads * 512;
    float *dp_ref = nullptr, *dp_legacy = nullptr, *dp_new = nullptr, *dp_reg = nullptr;
    __nv_bfloat16 *do_ref = nullptr, *do_legacy = nullptr, *do_new = nullptr, *do_reg = nullptr;
    CK(cudaMalloc(&dp_ref, pn * sizeof(float)));
    CK(cudaMalloc(&dp_legacy, pn * sizeof(float)));
    CK(cudaMalloc(&dp_new, pn * sizeof(float)));
    CK(cudaMalloc(&dp_reg, pn * sizeof(float)));
    CK(cudaMalloc(&do_ref, on * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&do_legacy, on * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&do_new, on * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&do_reg, on * sizeof(__nv_bfloat16)));

    dim3 g_ref(heads, splits, rows);
    dim3 g_mma(splits, rows, (heads + 15) / 16);
    dim3 g_merge(heads, rows, 1);

    CK(cudaFuncSetAttribute(hy4_mla_batch_partial_mma_legacy,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            LEGACY_SMEM_BYTES));

    // 1. Scalar FP32 reference
    hy4_mla_batch_partial<<<g_ref, 256>>>(
        dq, dcache, dtable, dindices, dp_ref, position, page_size, columns,
        window, count, splits, heads, index_stride);
    hy4_mla_batch_merge<<<g_merge, 256>>>(dp_ref, dsink, do_ref, splits, heads);

    // 2. Legacy 100.5 KB single-P MMA
    hy4_mla_batch_partial_mma_legacy<<<g_mma, 256, LEGACY_SMEM_BYTES>>>(
        dq, dcache, dtable, dindices, dp_legacy, position, page_size, columns,
        window, count, splits, heads, index_stride);
    hy4_mla_batch_merge<<<g_merge, 256>>>(dp_legacy, dsink, do_legacy, splits, heads);

    // 3. New P1.1 21.9 KB streaming + split-P MMA (no cudaFuncSetAttribute needed!)
    hy4_mla_batch_partial_mma<<<g_mma, 256, MLM_SMEM_BYTES>>>(
        dq, dcache, dtable, dindices, dp_new, position, page_size, columns,
        window, count, splits, heads, index_stride);
    hy4_mla_batch_merge<<<g_merge, 256>>>(dp_new, dsink, do_new, splits, heads);

    // 4. Variant B: 19.3 KB pure register-streaming + split-P MMA
    hy4_mla_batch_partial_mma_regstream<<<g_mma, 256, REGSTREAM_SMEM_BYTES>>>(
        dq, dcache, dtable, dindices, dp_reg, position, page_size, columns,
        window, count, splits, heads, index_stride);
    hy4_mla_batch_merge<<<g_merge, 256>>>(dp_reg, dsink, do_reg, splits, heads);

    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<float> hp_ref(pn), hp_leg(pn), hp_new(pn), hp_reg(pn);
    std::vector<__nv_bfloat16> ho_ref(on), ho_leg(on), ho_new(on), ho_reg(on);
    CK(cudaMemcpy(hp_ref.data(), dp_ref, pn * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hp_leg.data(), dp_legacy, pn * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hp_new.data(), dp_new, pn * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hp_reg.data(), dp_reg, pn * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_ref.data(), do_ref, on * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_leg.data(), do_legacy, on * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_new.data(), do_new, on * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_reg.data(), do_reg, on * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    Metrics m_p_leg = compare_f32(hp_ref, hp_leg);
    Metrics m_p_new = compare_f32(hp_ref, hp_new);
    Metrics m_p_reg = compare_f32(hp_ref, hp_reg);
    Metrics m_o_leg = compare_bf16(ho_ref, ho_leg);
    Metrics m_o_new = compare_bf16(ho_ref, ho_new);
    Metrics m_o_reg = compare_bf16(ho_ref, ho_reg);

    printf("=== %s (rows=%u heads=%u splits=%u window=%u pos=%u) ===\n",
           label, rows, heads, splits, window, position);
    printf("  [partials vs scalar FP32]\n");
    printf("    legacy single-P (100.5 KB): max_abs=%.6e  rel_l2=%.6e\n", m_p_leg.max_abs, m_p_leg.rel_l2);
    printf("    P1.1   split-P  ( 21.9 KB): max_abs=%.6e  rel_l2=%.6e\n", m_p_new.max_abs, m_p_new.rel_l2);
    printf("    regstr split-P  ( 19.3 KB): max_abs=%.6e  rel_l2=%.6e\n", m_p_reg.max_abs, m_p_reg.rel_l2);
    printf("  [merged BF16 out vs scalar FP32]\n");
    printf("    legacy single-P (100.5 KB): max_abs=%.6e  rel_l2=%.6e\n", m_o_leg.max_abs, m_o_leg.rel_l2);
    printf("    P1.1   split-P  ( 21.9 KB): max_abs=%.6e  rel_l2=%.6e\n", m_o_new.max_abs, m_o_new.rel_l2);
    printf("    regstr split-P  ( 19.3 KB): max_abs=%.6e  rel_l2=%.6e\n", m_o_reg.max_abs, m_o_reg.rel_l2);

    if (m_p_new.rel_l2 > m_p_leg.rel_l2 || m_p_new.max_abs > 0.02) {
        fprintf(stderr, "FAIL: P1.1 split-P accuracy regression!\n");
        exit(1);
    }

    if (do_bench) {
        const int warmup = 20;
        const int iters = 100;
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));

        auto time_it = [&](auto fn) -> float {
            for (int i = 0; i < warmup; ++i) fn();
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(ev0));
            for (int i = 0; i < iters; ++i) fn();
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            return ms / iters;
        };

        float ms_ref = time_it([&] {
            hy4_mla_batch_partial<<<g_ref, 256>>>(
                dq, dcache, dtable, dindices, dp_ref, position, page_size,
                columns, window, count, splits, heads, index_stride);
        });
        float ms_leg = time_it([&] {
            hy4_mla_batch_partial_mma_legacy<<<g_mma, 256, LEGACY_SMEM_BYTES>>>(
                dq, dcache, dtable, dindices, dp_legacy, position, page_size,
                columns, window, count, splits, heads, index_stride);
        });
        float ms_new = time_it([&] {
            hy4_mla_batch_partial_mma<<<g_mma, 256, MLM_SMEM_BYTES>>>(
                dq, dcache, dtable, dindices, dp_new, position, page_size,
                columns, window, count, splits, heads, index_stride);
        });
        float ms_reg = time_it([&] {
            hy4_mla_batch_partial_mma_regstream<<<g_mma, 256, REGSTREAM_SMEM_BYTES>>>(
                dq, dcache, dtable, dindices, dp_reg, position, page_size,
                columns, window, count, splits, heads, index_stride);
        });

        printf("  [GPU kernel time (%d iters)]\n", iters);
        printf("    scalar FP32 reference:           %7.3f ms (1.00x)\n", ms_ref);
        printf("    legacy MMA (100.5 KB, 1 CTA/SM): %7.3f ms (%.2fx vs scalar)\n",
               ms_leg, ms_ref / ms_leg);
        printf("    P1.1   MMA ( 21.9 KB, 4 CTA/SM): %7.3f ms (%.2fx vs scalar, %.2fx vs legacy)\n",
               ms_new, ms_ref / ms_new, ms_leg / ms_new);
        printf("    regstr MMA ( 19.3 KB, 4 CTA/SM): %7.3f ms (%.2fx vs scalar, %.2fx vs legacy)\n",
               ms_reg, ms_ref / ms_reg, ms_leg / ms_reg);

        CK(cudaEventDestroy(ev0));
        CK(cudaEventDestroy(ev1));
    }

    CK(cudaFree(dq));
    CK(cudaFree(dcache));
    CK(cudaFree(dtable));
    if (dindices) CK(cudaFree(dindices));
    CK(cudaFree(dsink));
    CK(cudaFree(dp_ref));
    CK(cudaFree(dp_legacy));
    CK(cudaFree(dp_new));
    CK(cudaFree(dp_reg));
    CK(cudaFree(do_ref));
    CK(cudaFree(do_legacy));
    CK(cudaFree(do_new));
    CK(cudaFree(do_reg));
}

int main() {
    cudaFuncAttributes attr_leg{}, attr_new{}, attr_reg{};
    CK(cudaFuncGetAttributes(&attr_leg, hy4_mla_batch_partial_mma_legacy));
    CK(cudaFuncGetAttributes(&attr_new, hy4_mla_batch_partial_mma));
    CK(cudaFuncGetAttributes(&attr_reg, hy4_mla_batch_partial_mma_regstream));
    printf("Kernel attributes:\n");
    printf("  legacy MMA: dyn_smem=%6u B, numRegs=%d\n", (unsigned)LEGACY_SMEM_BYTES, attr_leg.numRegs);
    printf("  P1.1   MMA: dyn_smem=%6u B, numRegs=%d\n", (unsigned)MLM_SMEM_BYTES, attr_new.numRegs);
    printf("  regstr MMA: dyn_smem=%6u B, numRegs=%d\n\n", (unsigned)REGSTREAM_SMEM_BYTES, attr_reg.numRegs);

    run_case("DSA prefill (TP2)", 64, 16, 16, 2048, 0, 2048, true);
    run_case("SWA prefill (TP2)", 8, 16, 16, 512, 512, 2048, true);
    run_case("SWA prefill (32h)", 8, 32, 16, 512, 512, 2048, false);
    run_case("DSA partial boundary", 64, 16, 16, 2048, 0, 100, false);

    printf("\nALL P1.1 MLA STREAMING + SPLIT-P PARITY CHECKS PASSED\n");
    return 0;
}
