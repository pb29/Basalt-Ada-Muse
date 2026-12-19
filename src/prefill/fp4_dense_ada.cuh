// src/prefill/fp4_dense_ada.cuh - Ada (sm_89) E2M1 quantizer and FP16 m16n8k16 GEMM/SwiGLU fallback.
#pragma once

struct AdaParams {
    const uint8_t* w0;
    const uint8_t* w1;
    const float* ws0;
    const float* ws1;
    const uint8_t* act;
    const float* gs;
    void* dst;
    float* amax;
    int64_t ld;
    int rows, K, tokens, tok_tiles;
    // F32 SwiGLU (optional): the output quantized as quantize_static quantizes it, in place of dst: codes [tokens][cols / 2],
    // scales in token tiles, q_gs[t] = *q_g
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    const float* q_g;
    int q_cols;
};

__device__ __forceinline__ uint32_t ada_su(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t ada_ue4m3_f16x2(uint32_t sb) {
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(sb));
    return d;
}
__device__ __forceinline__ void ada_decode_16_f16(uint2 codes, uint8_t sb, uint4& out0, uint4& out1) {
    static constexpr uint16_t kE2M1[16] = {
        0x0000, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600,
        0x8000, 0xb800, 0xbc00, 0xbe00, 0xc000, 0xc200, 0xc400, 0xc600,
    };
    const uint32_t s2 = ada_ue4m3_f16x2(sb);
    const __half2 sh = *reinterpret_cast<const __half2*>(&s2);
    auto cvt4 = [&](uint32_t u) -> uint4 {
        uint32_t d[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (u >> (j * 8)) & 0xffu;
            const uint32_t p = (uint32_t) kE2M1[byte & 0xfu] | ((uint32_t) kE2M1[byte >> 4] << 16);
            const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&p), sh);
            d[j] = *reinterpret_cast<const uint32_t*>(&r);
        }
        return make_uint4(d[0], d[1], d[2], d[3]);
    };
    out0 = cvt4(codes.x);
    out1 = cvt4(codes.y);
}
__device__ __forceinline__ int ada_sw128(int row, int byte) { return row * 128 + (byte ^ ((row & 7) << 4)); }
__device__ __forceinline__ void ada_ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ada_ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ada_mma_f16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                            unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
__global__ void __launch_bounds__(128) fp4_dense_ada_kernel(const __grid_constant__ AdaParams p) {
    constexpr int kAdaBT = 64, kAdaBR = 64, kAdaBK = 64;
    constexpr int kBBranches = SWIGLU ? 2 : 1;
    __shared__ __align__(128) uint8_t a_smem[kAdaBT * 128];
    __shared__ __align__(128) uint8_t b_smem[kBBranches * kAdaBR * 128];

    const int tok_tile = (int) blockIdx.x % p.tok_tiles;
    const int row_begin = ((int) blockIdx.x / p.tok_tiles) * kAdaBR;
    const int token_begin = tok_tile * kAdaBT;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp >> 1, wrw = warp & 1;

    const uint8_t* const a_scales = p.act + (size_t) p.tokens * (size_t) (p.K / 2);
    const uint8_t* const w0_scales = p.w0 + (size_t) p.rows * (size_t) (p.K / 2);
    const uint8_t* const w1_scales = SWIGLU ? (p.w1 + (size_t) p.rows * (size_t) (p.K / 2)) : nullptr;

    float acc[2][SWIGLU ? 8 : 4][4] = {};
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

    for (int k0 = 0; k0 < p.K; k0 += kAdaBK) {
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * 128;
            const int r = idx >> 2, lg = idx & 3;
            const int t = token_begin + r, g = (k0 >> 4) + lg;
            uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0);
            if (t < p.tokens) {
                const uint2 codes = *reinterpret_cast<const uint2*>(p.act + (size_t) t * (p.K / 2) + (k0 / 2) + lg * 8);
                const uint8_t sb = a_scales[((size_t) (t / 256) * (p.K / 256) + (g / 16)) * 4096 + (t % 256) * 16 + (g & 15)];
                ada_decode_16_f16(codes, sb, o0, o1);
            }
            *reinterpret_cast<uint4*>(a_smem + ada_sw128(r, lg * 32)) = o0;
            *reinterpret_cast<uint4*>(a_smem + ada_sw128(r, lg * 32 + 16)) = o1;
        }
#pragma unroll
        for (int iter = 0; iter < 2 * kBBranches; ++iter) {
            const int idx = tid + iter * 128;
            const int branch = idx >= 256 ? 1 : 0;
            const int li = idx & 255;
            const int r = li >> 2, lg = li & 3;
            const int wr = row_begin + r, g = (k0 >> 4) + lg;
            const uint8_t* wp = branch ? p.w1 : p.w0;
            const uint8_t* wsp = branch ? w1_scales : w0_scales;
            const uint2 codes = *reinterpret_cast<const uint2*>(wp + (size_t) wr * (p.K / 2) + (k0 / 2) + lg * 8);
            const uint8_t sb = wsp[basalt::kernels::nvfp4p::scale_index(wr, g, p.K)];
            uint4 o0, o1;
            ada_decode_16_f16(codes, sb, o0, o1);
            *reinterpret_cast<uint4*>(b_smem + ada_sw128(branch * kAdaBR + r, lg * 32)) = o0;
            *reinterpret_cast<uint4*>(b_smem + ada_sw128(branch * kAdaBR + r, lg * 32 + 16)) = o1;
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned af[2][4], bf[SWIGLU ? 8 : 4][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                ada_ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          ada_su(a_smem + ada_sw128(wtk * 32 + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mn = 0; mn < (SWIGLU ? 8 : 4); ++mn) {
                const int br = SWIGLU ? (mn >= 4 ? 1 : 0) : 0;
                const int f = mn & 3;
                ada_ldsm2(bf[mn][0], bf[mn][1],
                          ada_su(b_smem + ada_sw128(br * kAdaBR + wrw * 32 + f * 8 + b_row, ks * 32 + b_col)));
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int mn = 0; mn < (SWIGLU ? 8 : 4); ++mn)
                    ada_mma_f16(acc[mt][mn], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[mn][0], bf[mn][1]);
        }
        __syncthreads();
    }

    const float s0 = *p.ws0;
    const float s1 = SWIGLU ? *p.ws1 : 0.0f;
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = token_begin + wtk * 32 + mm * 16 + (lane >> 2) + 8 * h;
            // a quantized SwiGLU runs every token of the tile, as zeros past the call's (its group shuffles take the
            // whole warp, and its scales are zero)
            const bool live = t < p.tokens;
            if (!live && !(SWIGLU && F32 && p.q_codes)) continue;
            const float g = live ? p.gs[t] : 0.0f;
            const int r0 = row_begin + wrw * 32 + 2 * (lane & 3);
            if constexpr (SWIGLU) {
                const float ag = __fmul_rn(g, s0), au = __fmul_rn(g, s1);
                if constexpr (F32) {
                    float v[4][2];
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        const float gg0 = __fmul_rn(acc[mm][f][2 * h], ag);
                        const float uu0 = __fmul_rn(acc[mm][f + 4][2 * h], au);
                        const float gg1 = __fmul_rn(acc[mm][f][2 * h + 1], ag);
                        const float uu1 = __fmul_rn(acc[mm][f + 4][2 * h + 1], au);
                        v[f][0] = live ? __fmul_rn(kernels::silu_quotient(gg0), uu0) : 0.0f;
                        v[f][1] = live ? __fmul_rn(kernels::silu_quotient(gg1), uu1) : 0.0f;
                    }
                    if (!p.q_codes) {   // swiglu_f32: the FP32 rows straight from the accumulators
                        float* const out = static_cast<float*>(p.dst) + (int64_t) t * p.ld + r0;
#pragma unroll
                        for (int f = 0; f < 4; ++f) *reinterpret_cast<float2*>(out + 8 * f) = make_float2(v[f][0], v[f][1]);
                        continue;
                    }
                    // quantize_static's arithmetic on the warp half's two groups of 16 outputs (fragments 0-1 and 2-3):
                    // the four lanes of a token hold pairs 4 f' + (lane & 3) of a group, codes byte (lane & 3) and
                    // 4 + (lane & 3); one lane of each group writes its scale
                    const float qg = *p.q_g;
                    const float raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f;
                    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        float m = 0.0f;
#pragma unroll
                        for (int f = 2 * grp; f < 2 * grp + 2; ++f) m = fmaxf(m, fmaxf(fabsf(v[f][0]), fabsf(v[f][1])));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                        const float sd_g = sd * qg;
                        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
                        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                        uint32_t w[2];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int f = 2 * grp + k;
                            // E2M1 RN-satfinite without sm_100's cvt instruction: quantize_kernel's software rounding, same pairing
                            auto e2m1 = [](float val) -> uint32_t {
                                const float a = fabsf(val);
                                const uint32_t code = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3
                                                    : a <= 2.5f  ? 4 : a < 3.5f  ? 5 : a <= 5.0f  ? 6 : 7;
                                return code | (val < 0.0f && code ? 8u : 0u);
                            };
                            const uint32_t c = e2m1(v[f][0] * inv) | (e2m1(v[f][1] * inv) << 4);   // v[f][0] the low nibble, as the hardware cvt put it
                            w[k] = (uint32_t) (c & 0xff) << (8 * (lane & 3));
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 1);
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 2);
                        }
                        const int b = (row_begin + wrw * 32) / 16 + grp;   // the group's index in the row
                        if ((lane & 3) == grp) {
                            if (live) *reinterpret_cast<uint2*>(p.q_codes + (int64_t) t * (p.q_cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
                            p.q_scales[((int64_t) (t / 256) * (p.q_cols / 256) + b / 16) * 4096 + (t % 256) * 16 + (b & 15)] =
                                (uint8_t) sb;
                        }
                    }
                    if (live && row_begin == 0 && wrw == 0 && (lane & 3) == 0) p.q_gs[t] = qg;
                    continue;
                }
                __nv_bfloat16* const out = static_cast<__nv_bfloat16*>(p.dst) + (int64_t) t * p.ld + r0;
                float m = 0.0f;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const float gg0 = __fmul_rn(acc[mm][f][2 * h], ag);
                    const float uu0 = __fmul_rn(acc[mm][f + 4][2 * h], au);
                    const float gg1 = __fmul_rn(acc[mm][f][2 * h + 1], ag);
                    const float uu1 = __fmul_rn(acc[mm][f + 4][2 * h + 1], au);
                    const float v0 = __fmul_rn(kernels::silu_quotient(gg0), uu0);
                    const float v1 = __fmul_rn(kernels::silu_quotient(gg1), uu1);
                    const __nv_bfloat162 hv = __floats2bfloat162_rn(v0, v1);
                    m = fmaxf(m, fmaxf(fabsf(__low2float(hv)), fabsf(__high2float(hv))));
                    *reinterpret_cast<__nv_bfloat162*>(out + 8 * f) = hv;
                }
                if (p.amax) {
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    if ((lane & 3) == 0) atomicMax(reinterpret_cast<int*>(p.amax + t), __float_as_int(m));
                }
            } else if constexpr (BF) {
                const float alpha = __fmul_rn(g, s0);
                __nv_bfloat16* const out = static_cast<__nv_bfloat16*>(p.dst) + (int64_t) t * p.ld + r0;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha),
                                           __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                    if constexpr (ADD) {
                        const float2 res = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(out + 8 * f));
                        v = make_float2(__fadd_rn(res.x, v.x), __fadd_rn(res.y, v.y));
                    }
                    *reinterpret_cast<__nv_bfloat162*>(out + 8 * f) = __floats2bfloat162_rn(v.x, v.y);
                }
            } else {
                const float alpha = __fmul_rn(g, s0);
                float* const out = static_cast<float*>(p.dst) + (int64_t) t * p.ld + r0;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha),
                                           __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                    if constexpr (ADD) {
                        const float2 res = __ldcg(reinterpret_cast<const float2*>(out + 8 * f));
                        v = make_float2(__fadd_rn(res.x, v.x), __fadd_rn(res.y, v.y));
                    }
                    *reinterpret_cast<float2*>(out + 8 * f) = v;
                }
            }
        }
}

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
void launch_ada(const void* w0, const void* w1, const float* ws0, const float* ws1, int64_t rows, int64_t K,
                const void* act, const float* gs, int64_t tokens, void* dst, int64_t ld, float* amax, cudaStream_t s,
                uint8_t* q_codes = nullptr, uint8_t* q_scales = nullptr, float* q_gs = nullptr,
                const float* q_g = nullptr, int q_cols = 0) {
    AdaParams p{};
    p.w0 = static_cast<const uint8_t*>(w0);
    p.w1 = static_cast<const uint8_t*>(w1);
    p.ws0 = ws0;
    p.ws1 = ws1;
    p.act = static_cast<const uint8_t*>(act);
    p.gs = gs;
    p.dst = dst;
    p.amax = amax;
    p.ld = ld;
    p.rows = (int) rows;
    p.K = (int) K;
    p.tokens = (int) tokens;
    p.tok_tiles = (int) ((tokens + 63) / 64);
    p.q_codes = q_codes;
    p.q_scales = q_scales;
    p.q_gs = q_gs;
    p.q_g = q_g;
    p.q_cols = q_cols;
    const int row_tiles = (int) (rows / 64);
    fp4_dense_ada_kernel<SWIGLU, ADD, BF, F32><<<(unsigned) (row_tiles * p.tok_tiles), 128, 0, s>>>(p);
    ck(cudaGetLastError(), "product");
}
