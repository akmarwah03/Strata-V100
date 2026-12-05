// src/prefill/gdn_tc_v70.cuh - Volta (sm_70) mma.m8n8k4 chunked DeltaNet recurrence (STRATA_GDN_TC_V70=1).
//
// Included inside the anonymous namespace of src/prefill/kernels.cu under #if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60).
// Uses S, HK, HV, C, VPK, GCH, GSB, GTP from kernels.cu and gtc_warp_max / gtc_pow2 / gtc_scale_exp / gtc_split_store4 from gdn_tc.cuh.
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define STRATA_GDN_TC_V70_ARCH 1
#else
#define STRATA_GDN_TC_V70_ARCH 0
#endif

constexpr int GTC70_KP = S + 8;     // 136 halfs (16-B aligned)
constexpr int GTC70_KTP = GCH + 8;  // 40 halfs (16-B aligned)
constexpr int GTC70_PP = GCH + 8;   // 40 halfs (16-B aligned)
constexpr int GTC70_VP = S + 4;     // 132 floats

__device__ __forceinline__ void gtc70_mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if STRATA_GDN_TC_V70_ARCH
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) c; (void) a0; (void) a1; (void) b0; (void) b1; __trap();
#endif
}

__device__ __forceinline__ float gtc70_qp2_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    return v;
}

__device__ __forceinline__ uint32_t gtc70_pack_h2(float x0, float x1) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    return cv.u;
}

__device__ __forceinline__ void gtc70_tile_to_a8(const float (&c)[8], float scale, int ccol,
                                                 uint32_t& ah0, uint32_t& ah1, uint32_t& ah2, uint32_t& ah3) {
    const uint32_t h01 = gtc70_pack_h2(c[0] * scale, c[1] * scale);
    const uint32_t h23 = gtc70_pack_h2(c[2] * scale, c[3] * scale);
    const uint32_t h45 = gtc70_pack_h2(c[4] * scale, c[5] * scale);
    const uint32_t h67 = gtc70_pack_h2(c[6] * scale, c[7] * scale);
    const uint32_t th0 = __shfl_xor_sync(0xffffffffu, ccol == 0 ? h23 : h01, 2);
    const uint32_t th1 = __shfl_xor_sync(0xffffffffu, ccol == 0 ? h67 : h45, 2);
    ah0 = ccol == 0 ? h01 : th0;
    ah1 = ccol == 0 ? th0 : h23;
    ah2 = ccol == 0 ? h45 : th1;
    ah3 = ccol == 0 ? th1 : h67;
}

constexpr size_t kTc70PrepSmem = (size_t) 4 * GCH * GTC70_KP * 2 + 2 * GCH * GTP * 4;
constexpr size_t kTc70ScanSmem =
    (size_t) 2 * GCH * GTC70_KP * 2 +
    (size_t) S * GTC70_KTP * 2 +
    (size_t) 2 * GCH * GTC70_PP * 2 +
    (size_t) GCH * GTC70_VP * 4 +
    (size_t) GCH * 16 + 16;

struct Gtc70Scratch {
    uint16_t* ti;
    float* te;
    float4* sc;
    uint16_t* kq;
    uint16_t* pi;
};

constexpr size_t kTc70TiBytes = (size_t) GTC_NB * HV * GCH * GCH * 2;
constexpr size_t kTc70TeBytes = (size_t) GTC_NB * HV * 4;
constexpr size_t kTc70ScBytes = (size_t) GTC_NB * HV * GCH * 16;
constexpr size_t kTc70KqBytes = (size_t) GTC_NB * HK * 3 * GCH * S * 2;
constexpr size_t kTc70PiBytes = (size_t) GTC_NB * HV * GCH * GCH * 2;

Gtc70Scratch gdn_tc70_scratch() {
    static unsigned char* bufs[64] = {};
    Gtc70Scratch r = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return r; }
    if (bufs[dev] == nullptr &&
        cudaMalloc((void**) &bufs[dev], kTc70TiBytes + kTc70TeBytes + kTc70ScBytes + kTc70KqBytes + kTc70PiBytes) != cudaSuccess) {
        cudaGetLastError();
        bufs[dev] = nullptr;
        return r;
    }
    unsigned char* p = bufs[dev];
    r.ti = reinterpret_cast<uint16_t*>(p);
    r.te = reinterpret_cast<float*>(p + kTc70TiBytes);
    r.sc = reinterpret_cast<float4*>(p + kTc70TiBytes + kTc70TeBytes);
    r.kq = reinterpret_cast<uint16_t*>(p + kTc70TiBytes + kTc70TeBytes + kTc70ScBytes);
    r.pi = reinterpret_cast<uint16_t*>(p + kTc70TiBytes + kTc70TeBytes + kTc70ScBytes + kTc70KqBytes);
    return r;
}

__global__ void __launch_bounds__(256) gdn_tc70_prep_kernel(
    const float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ beta,
    uint16_t* __restrict__ ti, float* __restrict__ te, float4* __restrict__ sc,
    uint16_t* __restrict__ kq, uint16_t* __restrict__ pi, int64_t t0, int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);
    float* skk = gsm + 4 * GCH * GTC70_KP / 2;
    float* sqk = skk + GCH * GTP;
    float* sa = gsm;

    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);
    const int crow = (lane & 1) + 4 * (lane >> 4), ccol = lane & 2;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);

    const int j = warp % VPK, vh = qh + j * HK, i = lane;
    const bool pv = warp < 2 * VPK && i < n;
    const float b = pv ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = pv ? gate[(tb + i) * HV + vh] : 0.0f;

    uint16_t* img = kq + ((size_t) ch * HK + qh) * 3 * GCH * S;
    {
        constexpr int NP4 = GCH * S / 4 / 256;
        float4 kv[NP4], qv[NP4];
#pragma unroll
        for (int m = 0; m < NP4; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int m = 0; m < NP4; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            const int o = t * GTC70_KP + r;
            gtc_split_store4(im + o, im + GCH * GTC70_KP + o, kv[m], 256.0f);
            gtc_split_store4(im + 2 * GCH * GTC70_KP + o, im + 3 * GCH * GTC70_KP + o, qv[m], 256.0f);
            *reinterpret_cast<uint2*>(img + t * S + r) = *reinterpret_cast<const uint2*>(im + o);
            *reinterpret_cast<uint2*>(img + GCH * S + t * S + r) = *reinterpret_cast<const uint2*>(im + 2 * GCH * GTC70_KP + o);
        }
    }
    __syncthreads();

    // Write K^T [S][GCH] coalesced for scan step (e)
    {
        uint16_t* kt_out = img + 2 * GCH * S;
        for (int p = tid; p < S * (GCH / 8); p += 256) {
            const int r = p / (GCH / 8), t0_ = (p % (GCH / 8)) * 8;
            uint16_t tmp[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) tmp[m] = im[(t0_ + m) * GTC70_KP + r];
            *reinterpret_cast<uint4*>(kt_out + r * GCH + t0_) = *reinterpret_cast<const uint4*>(tmp);
        }
    }

    // f16x3 Gram products K K^T and Q K^T via mma884
    {
        const int pr = warp >> 2, rb = warp & 3;
        const int row_a = 8 * rb + jj, row_b = 8 * qp + jj;
        const uint16_t* ah_row = im + (2 * pr) * GCH * GTC70_KP + row_a * GTC70_KP;
        const uint16_t* al_row = ah_row + GCH * GTC70_KP;
        const uint16_t* bh_row = im + row_b * GTC70_KP;
        const uint16_t* bl_row = bh_row + GCH * GTC70_KP;
        float acc[8] = {};
#pragma unroll 4
        for (int ks = 0; ks < S / 4; ++ks) {
            const uint2 ah = *reinterpret_cast<const uint2*>(ah_row + 4 * ks);
            const uint2 al = *reinterpret_cast<const uint2*>(al_row + 4 * ks);
            const uint2 bh = *reinterpret_cast<const uint2*>(bh_row + 4 * ks);
            const uint2 bl = *reinterpret_cast<const uint2*>(bl_row + 4 * ks);
            gtc70_mma884(acc, al.x, al.y, bh.x, bh.y);
            gtc70_mma884(acc, ah.x, ah.y, bl.x, bl.y);
            gtc70_mma884(acc, ah.x, ah.y, bh.x, bh.y);
        }
        float* g = pr ? sqk : skk;
        const float sc_g = gtc_pow2(-16);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int t = 8 * rb + crow + 2 * ((q >> 1) & 1);
            const int c = 8 * qp + ccol + 4 * (q >> 2) + (q & 1);
            g[t * GTP + c] = c <= t ? acc[q] * sc_g : 0.0f;
        }
    }
    __syncthreads();
    if (warp >= 2 * VPK) return;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= VPK) {
        uint16_t* Ph = pi + ((int64_t) ch * HV + vh) * GCH * GCH;
#pragma unroll
        for (int t = 0; t < GCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p = (i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            Ph[t * GCH + i] = __half_as_ushort(__float2half_rn(p));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((int64_t) ch * HV + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float* a = sa + j * GCH * GTP;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = gtc_pow2(et);
    uint16_t* Th = ti + ((int64_t) ch * HV + vh) * GCH * GCH;
#pragma unroll
    for (int t = 0; t < GCH; ++t) Th[t * GCH + i] = __half_as_ushort(__float2half_rn(tv[t] * sT));
    if (i == 0) te[(int64_t) ch * HV + vh] = gtc_pow2(-et);
}

__global__ void __launch_bounds__(256, 1) gdn_tc70_scan_kernel(
    float* __restrict__ state, const float* __restrict__ h,
    const uint16_t* __restrict__ tig_, const float* __restrict__ teg,
    const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
    const uint16_t* __restrict__ pig, float* __restrict__ oc_out,
    int64_t t0, int nch, int64_t T) {
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* p16 = reinterpret_cast<uint16_t*>(gtc_sm);
    uint16_t* kh = p16; p16 += GCH * GTC70_KP;
    uint16_t* qh = p16; p16 += GCH * GTC70_KP;
    uint16_t* kht = p16; p16 += S * GTC70_KTP;
    uint16_t* th = p16; p16 += GCH * GTC70_PP;
    uint16_t* ph = p16; p16 += GCH * GTC70_PP;
    float* sv = reinterpret_cast<float*>(p16);
    float4* sc = reinterpret_cast<float4*>(sv + GCH * GTC70_VP);
    float* ste = reinterpret_cast<float*>(sc + GCH);

    const int vh = blockIdx.x, qhd = vh % HK;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);
    const int crow = (lane & 1) + 4 * (lane >> 4), ccol = lane & 2;
    const int qpg = qp >> 1, rph = qp & 1;
    const int c0 = 16 * warp + 8 * qpg, rhalf = 64 * rph;
    const size_t rs = (size_t) HV * S;

    float s[8][8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int sr = rhalf + 8 * j + ccol + 4 * (q >> 2) + (q & 1);
            const int vc = c0 + crow + 2 * ((q >> 1) & 1);
            s[j][q] = state[(size_t) sr * rs + (size_t) vh * S + vc];
        }
    const float out_scale = rsqrtf((float) S);

    const int kq_t0 = tid / 16, kq_r0 = (tid % 16) * 8;
    const int kq_t1 = (tid + 256) / 16, kq_r1 = ((tid + 256) % 16) * 8;
    const int kt_r0 = tid / 4, kt_c0 = (tid % 4) * 8;
    const int kt_r1 = (tid + 256) / 4, kt_c1 = ((tid + 256) % 4) * 8;
    const int tp_t = tid / 4, tp_c = (tid % 4) * 8;
    const int vt0 = tid / 32, vr0 = (tid % 32) * 4;

    uint4 r_kh0, r_kh1, r_qh0, r_qh1, r_kht0, r_kht1, r_th, r_ph;
    float4 r_v0, r_v1, r_v2, r_v3, r_sc;
    float r_ste = 0.0f;

    auto issue_loads = [&](int ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 3 * GCH * S;
        r_kh0 = __ldg(reinterpret_cast<const uint4*>(img + kq_t0 * S + kq_r0));
        r_kh1 = __ldg(reinterpret_cast<const uint4*>(img + kq_t1 * S + kq_r1));
        r_qh0 = __ldg(reinterpret_cast<const uint4*>(img + GCH * S + kq_t0 * S + kq_r0));
        r_qh1 = __ldg(reinterpret_cast<const uint4*>(img + GCH * S + kq_t1 * S + kq_r1));
        r_kht0 = __ldg(reinterpret_cast<const uint4*>(img + 2 * GCH * S + kt_r0 * GCH + kt_c0));
        r_kht1 = __ldg(reinterpret_cast<const uint4*>(img + 2 * GCH * S + kt_r1 * GCH + kt_c1));
        r_v0 = (vt0 + 0  < n) ? __ldg(reinterpret_cast<const float4*>(h + (c_t0 + vt0 + 0)  * C + 2 * HK * S + vh * S + vr0)) : make_float4(0,0,0,0);
        r_v1 = (vt0 + 8  < n) ? __ldg(reinterpret_cast<const float4*>(h + (c_t0 + vt0 + 8)  * C + 2 * HK * S + vh * S + vr0)) : make_float4(0,0,0,0);
        r_v2 = (vt0 + 16 < n) ? __ldg(reinterpret_cast<const float4*>(h + (c_t0 + vt0 + 16) * C + 2 * HK * S + vh * S + vr0)) : make_float4(0,0,0,0);
        r_v3 = (vt0 + 24 < n) ? __ldg(reinterpret_cast<const float4*>(h + (c_t0 + vt0 + 24) * C + 2 * HK * S + vh * S + vr0)) : make_float4(0,0,0,0);
        if (tid < 128) {
            r_th = __ldg(reinterpret_cast<const uint4*>(tig_ + ((int64_t) ch * HV + vh) * GCH * GCH + tp_t * GCH + tp_c));
            r_ph = __ldg(reinterpret_cast<const uint4*>(pig  + ((int64_t) ch * HV + vh) * GCH * GCH + tp_t * GCH + tp_c));
        }
        if (tid < GCH) r_sc = __ldg(scg + ((int64_t) ch * HV + vh) * GCH + tid);
        if (tid == 0) r_ste = __ldg(teg + (int64_t) ch * HV + vh);
    };
    auto commit_smem = [&]() {
        *reinterpret_cast<uint4*>(kh + kq_t0 * GTC70_KP + kq_r0) = r_kh0;
        *reinterpret_cast<uint4*>(kh + kq_t1 * GTC70_KP + kq_r1) = r_kh1;
        *reinterpret_cast<uint4*>(qh + kq_t0 * GTC70_KP + kq_r0) = r_qh0;
        *reinterpret_cast<uint4*>(qh + kq_t1 * GTC70_KP + kq_r1) = r_qh1;
        *reinterpret_cast<uint4*>(kht + kt_r0 * GTC70_KTP + kt_c0) = r_kht0;
        *reinterpret_cast<uint4*>(kht + kt_r1 * GTC70_KTP + kt_c1) = r_kht1;
        *reinterpret_cast<float4*>(sv + (vt0 + 0)  * GTC70_VP + vr0) = r_v0;
        *reinterpret_cast<float4*>(sv + (vt0 + 8)  * GTC70_VP + vr0) = r_v1;
        *reinterpret_cast<float4*>(sv + (vt0 + 16) * GTC70_VP + vr0) = r_v2;
        *reinterpret_cast<float4*>(sv + (vt0 + 24) * GTC70_VP + vr0) = r_v3;
        if (tid < 128) {
            *reinterpret_cast<uint4*>(th + tp_t * GTC70_PP + tp_c) = r_th;
            *reinterpret_cast<uint4*>(ph + tp_t * GTC70_PP + tp_c) = r_ph;
        }
        if (tid < GCH) sc[tid] = r_sc;
        if (tid == 0) *ste = r_ste;
    };

    if (nch > 0) issue_loads(0);
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        if (ch > 0) __syncthreads();
        commit_smem();
        __syncthreads();

        // (a) X^T = S0^T K^T and QS^T = S0^T Q^T
        float ms = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) ms = fmaxf(ms, fabsf(s[j][q]));
        const int es = gtc_scale_exp(gtc70_qp2_max(ms));
        const float sA = gtc_pow2(es);
        float bufA[4][8] = {}, bufB[4][8] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t ah0, ah1, ah2, ah3;
            gtc70_tile_to_a8(s[j], sA, ccol, ah0, ah1, ah2, ah3);
            const int r0 = rhalf + 8 * j;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tok = 8 * nt + jj;
                const uint2 kh0 = *reinterpret_cast<const uint2*>(kh + tok * GTC70_KP + r0);
                const uint2 kh1 = *reinterpret_cast<const uint2*>(kh + tok * GTC70_KP + r0 + 4);
                const uint2 qh0 = *reinterpret_cast<const uint2*>(qh + tok * GTC70_KP + r0);
                const uint2 qh1 = *reinterpret_cast<const uint2*>(qh + tok * GTC70_KP + r0 + 4);
                gtc70_mma884(bufA[nt], ah0, ah1, kh0.x, kh0.y);
                gtc70_mma884(bufA[nt], ah2, ah3, kh1.x, kh1.y);
                gtc70_mma884(bufB[nt], ah0, ah1, qh0.x, qh0.y);
                gtc70_mma884(bufB[nt], ah2, ah3, qh1.x, qh1.y);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                bufA[nt][q] += __shfl_xor_sync(0xffffffffu, bufA[nt][q], 4);
                bufB[nt][q] += __shfl_xor_sync(0xffffffffu, bufB[nt][q], 4);
            }

        // (b) Y^T = beta (V^T - e' X^T)
        const float eS = gtc_pow2(-(8 + es));
        float my = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int t0_ = 8 * nt + ccol;
            const float4 s0 = sc[t0_ + 0], s1 = sc[t0_ + 1], s4 = sc[t0_ + 4], s5 = sc[t0_ + 5];
            const int vc0 = c0 + crow, vc2 = vc0 + 2;
            bufA[nt][0] = s0.x * fmaf(-(s0.y * eS), bufA[nt][0], sv[(t0_ + 0) * GTC70_VP + vc0]);
            bufA[nt][1] = s1.x * fmaf(-(s1.y * eS), bufA[nt][1], sv[(t0_ + 1) * GTC70_VP + vc0]);
            bufA[nt][2] = s0.x * fmaf(-(s0.y * eS), bufA[nt][2], sv[(t0_ + 0) * GTC70_VP + vc2]);
            bufA[nt][3] = s1.x * fmaf(-(s1.y * eS), bufA[nt][3], sv[(t0_ + 1) * GTC70_VP + vc2]);
            bufA[nt][4] = s4.x * fmaf(-(s4.y * eS), bufA[nt][4], sv[(t0_ + 4) * GTC70_VP + vc0]);
            bufA[nt][5] = s5.x * fmaf(-(s5.y * eS), bufA[nt][5], sv[(t0_ + 5) * GTC70_VP + vc0]);
            bufA[nt][6] = s4.x * fmaf(-(s4.y * eS), bufA[nt][6], sv[(t0_ + 4) * GTC70_VP + vc2]);
            bufA[nt][7] = s5.x * fmaf(-(s5.y * eS), bufA[nt][7], sv[(t0_ + 5) * GTC70_VP + vc2]);
#pragma unroll
            for (int q = 0; q < 8; ++q) my = fmaxf(my, fabsf(bufA[nt][q]));
        }

        // (c) D^T = Y^T T^T
        const int ey = gtc_scale_exp(gtc70_qp2_max(my));
        const float sY = gtc_pow2(ey);
        const int nt_lo = rph ? 1 : 0, nt_hi = rph ? 2 : 3;
        float dt_loc[2][8] = {};
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t ah0, ah1, ah2, ah3;
            gtc70_tile_to_a8(bufA[kt], sY, ccol, ah0, ah1, ah2, ah3);
            if (kt < 2) {
                const int tok = 8 * nt_lo + jj;
                const uint2 th0 = *reinterpret_cast<const uint2*>(th + tok * GTC70_PP + 8 * kt);
                const uint2 th1 = *reinterpret_cast<const uint2*>(th + tok * GTC70_PP + 8 * kt + 4);
                gtc70_mma884(dt_loc[0], ah0, ah1, th0.x, th0.y);
                gtc70_mma884(dt_loc[0], ah2, ah3, th1.x, th1.y);
            }
            {
                const int tok = 8 * nt_hi + jj;
                const uint2 th0 = *reinterpret_cast<const uint2*>(th + tok * GTC70_PP + 8 * kt);
                const uint2 th1 = *reinterpret_cast<const uint2*>(th + tok * GTC70_PP + 8 * kt + 4);
                gtc70_mma884(dt_loc[1], ah0, ah1, th0.x, th0.y);
                gtc70_mma884(dt_loc[1], ah2, ah3, th1.x, th1.y);
            }
        }
        const float sYT = gtc_pow2(-ey) * (*ste);
        float md = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float d0 = dt_loc[0][q] * sYT, d1 = dt_loc[1][q] * sYT;
            const float p0 = __shfl_xor_sync(0xffffffffu, d0, 4);
            const float p1 = __shfl_xor_sync(0xffffffffu, d1, 4);
            bufA[0][q] = rph ? p0 : d0; bufA[1][q] = rph ? d0 : p0;
            bufA[2][q] = rph ? d1 : p1; bufA[3][q] = rph ? p1 : d1;
            md = fmaxf(md, fmaxf(fmaxf(fabsf(bufA[0][q]), fabsf(bufA[1][q])), fmaxf(fabsf(bufA[2][q]), fabsf(bufA[3][q]))));
        }

        // (d) O^T = e QS^T + D^T P^T
        const int ed = gtc_scale_exp(gtc70_qp2_max(md));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float ot_loc[2][8];
        {
            const int t0_lo = 8 * nt_lo + ccol, t0_hi = 8 * nt_hi + ccol;
            const float e0_lo = sc[t0_lo + 0].y * eO, e1_lo = sc[t0_lo + 1].y * eO;
            const float e4_lo = sc[t0_lo + 4].y * eO, e5_lo = sc[t0_lo + 5].y * eO;
            const float e0_hi = sc[t0_hi + 0].y * eO, e1_hi = sc[t0_hi + 1].y * eO;
            const float e4_hi = sc[t0_hi + 4].y * eO, e5_hi = sc[t0_hi + 5].y * eO;
            ot_loc[0][0] = (rph ? bufB[1][0] : bufB[0][0]) * e0_lo; ot_loc[0][1] = (rph ? bufB[1][1] : bufB[0][1]) * e1_lo;
            ot_loc[0][2] = (rph ? bufB[1][2] : bufB[0][2]) * e0_lo; ot_loc[0][3] = (rph ? bufB[1][3] : bufB[0][3]) * e1_lo;
            ot_loc[0][4] = (rph ? bufB[1][4] : bufB[0][4]) * e4_lo; ot_loc[0][5] = (rph ? bufB[1][5] : bufB[0][5]) * e5_lo;
            ot_loc[0][6] = (rph ? bufB[1][6] : bufB[0][6]) * e4_lo; ot_loc[0][7] = (rph ? bufB[1][7] : bufB[0][7]) * e5_lo;
            ot_loc[1][0] = (rph ? bufB[2][0] : bufB[3][0]) * e0_hi; ot_loc[1][1] = (rph ? bufB[2][1] : bufB[3][1]) * e1_hi;
            ot_loc[1][2] = (rph ? bufB[2][2] : bufB[3][2]) * e0_hi; ot_loc[1][3] = (rph ? bufB[2][3] : bufB[3][3]) * e1_hi;
            ot_loc[1][4] = (rph ? bufB[2][4] : bufB[3][4]) * e4_hi; ot_loc[1][5] = (rph ? bufB[2][5] : bufB[3][5]) * e5_hi;
            ot_loc[1][6] = (rph ? bufB[2][6] : bufB[3][6]) * e4_hi; ot_loc[1][7] = (rph ? bufB[2][7] : bufB[3][7]) * e5_hi;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t ah0, ah1, ah2, ah3;
            gtc70_tile_to_a8(bufA[kt], sD, ccol, ah0, ah1, ah2, ah3);
            if (kt < 2) {
                const int tok = 8 * nt_lo + jj;
                const uint2 ph0 = *reinterpret_cast<const uint2*>(ph + tok * GTC70_PP + 8 * kt);
                const uint2 ph1 = *reinterpret_cast<const uint2*>(ph + tok * GTC70_PP + 8 * kt + 4);
                gtc70_mma884(ot_loc[0], ah0, ah1, ph0.x, ph0.y);
                gtc70_mma884(ot_loc[0], ah2, ah3, ph1.x, ph1.y);
            }
            {
                const int tok = 8 * nt_hi + jj;
                const uint2 ph0 = *reinterpret_cast<const uint2*>(ph + tok * GTC70_PP + 8 * kt);
                const uint2 ph1 = *reinterpret_cast<const uint2*>(ph + tok * GTC70_PP + 8 * kt + 4);
                gtc70_mma884(ot_loc[1], ah0, ah1, ph0.x, ph0.y);
                gtc70_mma884(ot_loc[1], ah2, ah3, ph1.x, ph1.y);
            }
        }
        const float o_mul = sOi * out_scale;
        {
            const int nts[2] = {nt_lo, nt_hi};
#pragma unroll
            for (int idx = 0; idx < 2; ++idx) {
                const int nt = nts[idx];
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int t = 8 * nt + ccol + 4 * (q >> 2) + (q & 1);
                    if (t < n) {
                        const int vc = c0 + crow + 2 * ((q >> 1) & 1);
                        oc_out[(c_t0 + t) * rs + (size_t) vh * S + vc] = ot_loc[idx][q] * o_mul;
                    }
                }
            }
        }

        // Software-pipeline ch+1 global loads overlapped with step (e)
        if (ch + 1 < nch) issue_loads(ch + 1);

        // (e) S^T = eL S0^T + Dd^T K
        const float sPre = sc[GCH - 1].y * sO;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) s[j][q] *= sPre;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int t0_ = 8 * nt + ccol;
            const float f0 = sc[t0_ + 0].z * sD, f1 = sc[t0_ + 1].z * sD;
            const float f4 = sc[t0_ + 4].z * sD, f5 = sc[t0_ + 5].z * sD;
            bufA[nt][0] *= f0; bufA[nt][1] *= f1;
            bufA[nt][2] *= f0; bufA[nt][3] *= f1;
            bufA[nt][4] *= f4; bufA[nt][5] *= f5;
            bufA[nt][6] *= f4; bufA[nt][7] *= f5;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t ah0, ah1, ah2, ah3;
            gtc70_tile_to_a8(bufA[kt], 1.0f, ccol, ah0, ah1, ah2, ah3);
            const int tbase = 8 * kt;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = rhalf + 8 * j + jj;
                const uint2 bh0 = *reinterpret_cast<const uint2*>(kht + r * GTC70_KTP + tbase);
                const uint2 bh1 = *reinterpret_cast<const uint2*>(kht + r * GTC70_KTP + tbase + 4);
                gtc70_mma884(s[j], ah0, ah1, bh0.x, bh0.y);
                gtc70_mma884(s[j], ah2, ah3, bh1.x, bh1.y);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) s[j][q] *= sOi;
    }

#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int sr = rhalf + 8 * j + ccol + 4 * (q >> 2) + (q & 1);
            const int vc = c0 + crow + 2 * ((q >> 1) & 1);
            state[(size_t) sr * rs + (size_t) vh * S + vc] = s[j][q];
        }
}

cudaError_t gdn_rec_tc_v70(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                           cudaStream_t cs) {
    if (T <= 0) return cudaSuccess;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return cudaErrorNotSupported; }
    static bool attr_ok[64] = {};
    if (!attr_ok[dev]) {
        const cudaError_t e1 = cudaFuncSetAttribute(gdn_tc70_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTc70PrepSmem);
        const cudaError_t e2 = cudaFuncSetAttribute(gdn_tc70_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTc70ScanSmem);
        if (e1 != cudaSuccess || e2 != cudaSuccess) { cudaGetLastError(); return cudaErrorNotSupported; }
        attr_ok[dev] = true;
    }
    const Gtc70Scratch sc = gdn_tc70_scratch();
    if (!sc.ti) return cudaErrorMemoryAllocation;
    for (int64_t t0 = 0; t0 < T; t0 += GSB) {
        const int64_t rem = T - t0 < GSB ? T - t0 : GSB;
        const int nch = (int) ((rem + GCH - 1) / GCH);
        gdn_tc70_prep_kernel<<<dim3((unsigned) nch, HK), 256, kTc70PrepSmem, cs>>>(
            h, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
        gdn_tc70_scan_kernel<<<HV, 256, kTc70ScanSmem, cs>>>(
            state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
    }
    return cudaGetLastError();
}

#endif
