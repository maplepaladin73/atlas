// SPDX-License-Identifier: AGPL-3.0-only
// Low-smem streaming + split-precision P tensor-core hy4_mla_batch_partial:
// one CTA per (row, 128-key partition, 16-head tile).
//
//   scores  = (K[128 x 576] @ Q[576 x heads]) * 1/16      bf16 -> fp32
//   partial = (P_hi + P_lo)[heads x 128] @ K[128 x 512]   bf16 -> fp32
//
// Occupancy & precision design (P1.1):
//   1. GEMM1 streams K[128 x 576] directly from L2/global into MMA registers
//      while staging only sQ[16][584] (18.25 KB) in shared memory.
//   2. Single-pass 128-key FP32 softmax runs after GEMM1 (when sQ is dead),
//      avoiding two-chunk online rescaling drift.
//   3. Softmax probabilities P = exp(score - max) are decomposed into a
//      split-precision BF16 pair (P_hi, P_lo = P - float(P_hi)), restoring
//      ~16 mantissa bits of P precision via two accumulating PV MMAs.
//   4. GEMM2 reuses the dead sQ shared memory for sPt_hi[16][72], sPt_lo[16][72],
//      and a compact 16-key sK_v[16][520] tile (512 V dims only) loaded via
//      cp.async and transposed in hardware via ldmatrix.m8n8.x2.trans.
//   5. Total dynamic shared memory is 21,888 bytes (~21.4 KB, down from
//      100,544 bytes), fitting 4 CTAs/SM (32 warps/SM) on GB10 without
//      requiring >48 KB opt-in dynamic shared memory attributes.
//
// Gate: ATLAS_HY4_MLA_STREAM_MMA != "0" (and ATLAS_HY4_MLA_MMA != "0").

#include <cuda_bf16.h>

#define MLM_KEYS 128
#define MLM_KCH 64
#define MLM_KTILE 16
#define MLM_DIMS 512
#define MLM_SCORE_DIMS 576
#define MLM_KP 584
#define MLM_VP 520
#define MLM_HEADS 16
#define MLM_PP 72

// Dynamic shared carve (21,888 B total):
//   [0..512)     srows[128] (int)
//   [512..640)   sMaxD[16 * 2] (float: [0]=max, [1]=denom)
//   [640..21888) phase-multiplexed union:
//     Phase 1 (GEMM1):   sQ[16][584] bf16 (18,688 B)
//     Phase 2 (Softmax): sS[128][16] fp32 (8,192 B)
//     Phase 3 (GEMM2):   sPt_hi[16][72] bf16 (2,304 B)
//                      + sPt_lo[16][72] bf16 (2,304 B)
//                      + sK_v[16][520]  bf16 (16,640 B)
#define MLM_OFF_ROWS 0
#define MLM_OFF_MAXD (MLM_OFF_ROWS + MLM_KEYS * 4)
#define MLM_OFF_UNION (MLM_OFF_MAXD + MLM_HEADS * 2 * 4)
#define MLM_OFF_Q MLM_OFF_UNION
#define MLM_OFF_S MLM_OFF_UNION
#define MLM_OFF_PT_HI MLM_OFF_UNION
#define MLM_OFF_PT_LO (MLM_OFF_PT_HI + MLM_HEADS * MLM_PP * 2)
#define MLM_OFF_KV (MLM_OFF_PT_LO + MLM_HEADS * MLM_PP * 2)
#define MLM_SMEM_BYTES (MLM_OFF_KV + MLM_KTILE * MLM_VP * 2)

__device__ __forceinline__ void mlm_cp16(void* dst, const void* src, bool pred) {
    unsigned saddr = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(src), "r"(pred ? 16 : 0));
}

__device__ __forceinline__ void mlm_commit() {
    asm volatile("cp.async.commit_group;\n");
}
__device__ __forceinline__ void mlm_wait0() {
    asm volatile("cp.async.wait_group 0;\n");
}

// bf16 m16n8k16
__device__ __forceinline__ void mlm_mma(float& c0, float& c1, float& c2, float& c3,
                                        unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mlm_ldx4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                         const void* addr) {
    unsigned saddr = (unsigned)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

__device__ __forceinline__ void mlm_ldx2(unsigned& r0, unsigned& r1, const void* addr) {
    unsigned saddr = (unsigned)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(saddr));
}

__device__ __forceinline__ void mlm_ldx2t(unsigned& r0, unsigned& r1, const void* addr) {
    unsigned saddr = (unsigned)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(saddr));
}

extern "C" __global__ void __launch_bounds__(256, 4) hy4_mla_batch_partial_mma(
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
    __nv_bfloat16* sK_v = (__nv_bfloat16*)(smem + MLM_OFF_KV);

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

    // ---- resolve logical->physical rows for this partition ----
    // Mirrors hy4_mla_partial_impl: valid = logical>=0 && <=position && >=begin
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

    // ---- gather Q once (16 heads x 576 dims) overlapped with srows init ----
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

    const unsigned mt = warp & 3;   // GEMM1: 4 key m-tiles of 16
    const unsigned ht = warp >> 2;  // GEMM1: 2 head n-tiles of 8
    const unsigned n0 = warp * 64;  // GEMM2 dim base
    const unsigned ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const unsigned ac4 = (lane >> 4) * 8;
    const unsigned br = lane & 7;
    const unsigned bc2 = ((lane >> 3) & 1) * 8;

    // ---- Phase 1: GEMM1 streams K[128 x 576] from L2/global into regs ----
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

    // sQ is now dead; write all 128 x 16 scores into sS.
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

    // ---- Phase 2: single-pass FP32 softmax over all 128 keys ----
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

    // ---- Phase 3: GEMM2 with split-precision P (hi + lo) and 16-key sK_v ----
    float acc[8][4];
    memset(acc, 0, sizeof(acc));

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
        for (unsigned ks = 0; ks < MLM_KCH; ks += MLM_KTILE) {
            if (first + chunk * MLM_KCH + ks >= row_count) break;
            #pragma unroll
            for (unsigned i = tid; i < MLM_KTILE * (MLM_DIMS / 8);
                 i += blockDim.x) {
                unsigned k = i / (MLM_DIMS / 8);
                unsigned seg = i % (MLM_DIMS / 8);
                int phys = srows[chunk * MLM_KCH + ks + k];
                mlm_cp16(sK_v + k * MLM_VP + seg * 8,
                         phys >= 0 ? cache + (size_t)phys * 576 + seg * 8
                                   : cache,
                         phys >= 0);
            }
            mlm_commit();
            mlm_wait0();
            __syncthreads();

            unsigned a0, a1, a2, a3, l0, l1, l2, l3;
            mlm_ldx4(a0, a1, a2, a3, sPt_hi + ar * MLM_PP + ks + ac4);
            mlm_ldx4(l0, l1, l2, l3, sPt_lo + ar * MLM_PP + ks + ac4);
            #pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                unsigned b0, b1;
                unsigned kr = lane & 15;
                unsigned nc = n0 + nt * 8 + (lane >> 4) * 8;
                mlm_ldx2t(b0, b1, sK_v + kr * MLM_VP + nc);
                mlm_mma(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a0, a1, a2, a3, b0, b1);
                mlm_mma(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        l0, l1, l2, l3, b0, b1);
            }
            __syncthreads();
        }
    }

    // ---- epilogue: write partials ----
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
