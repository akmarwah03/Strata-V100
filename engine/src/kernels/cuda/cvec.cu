// src/kernels/cuda/cvec.cu - see include/strata/kernels/cvec.hpp.
#include "strata/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;
int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const int flag = g_on_host ? 1 : 0;
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        cudaMemcpy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "control vector: device allocation failed";
        t = DevTables{};
        return false;
    }
    return true;
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// one block per (stream, token): the pending write, then h . v over the stream, then the update
__global__ void cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            r[d] = xv;
        }
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    int prev = 0;   // a new vector replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].on);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (!upload_here(err)) return false;
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the flag
        cudaMemcpy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

bool cvec_tables(const float** dir, const float** s, const int** on) {
    if (!g_cvec.loaded()) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) return false;
    *dir = t.dir; *s = t.s; *on = t.on;
    return true;
}

// Fast float4-vectorized control vector kernel (n % 4 == 0, 128 threads = 4 warps, caches v in regs, 1 barrier)
__global__ void __launch_bounds__(128, 4)
cvec_vec4_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                 const int* __restrict__ on, int mode, int64_t layer, int n4, int hc, int64_t r_ld,
                 const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                 int64_t inj_ld, int write) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;
    if (!steer && !write) return;
    float4* r4 = reinterpret_cast<float4*>(R + t * r_ld + (int64_t) c * (n4 * 4));
    const float4* v4 = reinterpret_cast<const float4*>(dir + layer * (n4 * 4));
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float4* b4 = write ? reinterpret_cast<const float4*>(bo + t * bo_ld) : nullptr;
    constexpr int MAXK4 = 8;   // up to n4 = 1024 (n_embd = 4096)
    float4 x[MAXK4];
    float4 vv[MAXK4];
    float dot = 0.0f;
    const int tid = threadIdx.x;
#pragma unroll
    for (int k = 0; k < MAXK4; ++k) {
        const int d4 = tid + k * 128;
        if (d4 < n4) {
            float4 xv = r4[d4];
            if (write) {
                const float4 bv = b4[d4];
                xv.x = fmaf(bv.x, w, xv.x);
                xv.y = fmaf(bv.y, w, xv.y);
                xv.z = fmaf(bv.z, w, xv.z);
                xv.w = fmaf(bv.w, w, xv.w);
            }
            x[k] = xv;
            if (steer) {
                const float4 vk = __ldg(v4 + d4);
                vv[k] = vk;
                if (mode == 0) {
                    dot = fmaf(xv.x, vk.x, dot);
                    dot = fmaf(xv.y, vk.y, dot);
                    dot = fmaf(xv.z, vk.z, dot);
                    dot = fmaf(xv.w, vk.w, dot);
                }
            }
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[4];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((tid & 31) == 0) part[tid >> 5] = dot;
        __syncthreads();
        dot = ((part[0] + part[1]) + (part[2] + part[3])) * s;
    }
#pragma unroll
    for (int k = 0; k < MAXK4; ++k) {
        const int d4 = tid + k * 128;
        if (d4 < n4) {
            float4 xv = x[k];
            if (steer) {
                const float4 vk = vv[k];
                if (mode == 0) {
                    xv.x = fmaf(-dot, vk.x, xv.x);
                    xv.y = fmaf(-dot, vk.y, xv.y);
                    xv.z = fmaf(-dot, vk.z, xv.z);
                    xv.w = fmaf(-dot, vk.w, xv.w);
                } else {
                    xv.x += vk.x; xv.y += vk.y; xv.z += vk.z; xv.w += vk.w;
                }
            }
            r4[d4] = xv;
        }
    }
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    const dim3 grid((unsigned) g_cvec.hc, (unsigned) T);
    if ((g_cvec.n_embd & 3) == 0 && (r_ld & 3) == 0 && (!write || (bo_ld & 3) == 0) &&
        (((uintptr_t) R | (uintptr_t) t.dir | (write ? (uintptr_t) bo : 0u)) & 15u) == 0 &&
        g_cvec.n_embd <= 4096) {
        cvec_vec4_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, t.on, g_cvec.mode, layer,
                                                                  (int) (g_cvec.n_embd >> 2), (int) g_cvec.hc, r_ld,
                                                                  bo, bo_ld, inj, inj_ld, write ? 1 : 0);
    } else {
        cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, t.on, g_cvec.mode, layer,
                                                                (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                                inj, inj_ld, write ? 1 : 0);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

}  // namespace strata::kernels
