// Routed SwiGLU experts in the checkpoint's own math for prompt chunks: NVFP4 rows times NVFP4 weights on the
// block-scaled FP4 mma (sm_120a / sm_121a). Ported from upstream TensorFold's zig/kernels/cuda/ck_experts.cu
// (Apache-2.0, the TensorFold contributors): its row quantizer, weight packers and 128 x 128 prompt tile. Upstream's
// tile ends in relu^2 for Nemotron Super; here gate and up each end in bf16, a separate kernel forms the SwiGLU and
// quantizes it for down, and down writes bf16 pair rows as the W4A16 prompt kernel does.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../kernels/qmm_frag.cuh"
#include "mma4.cuh"
#include "nvfp4q.cuh"

namespace {

__device__ __forceinline__ float bf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ void unpack8(const uint4 u, float (&f)[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(p[i]);
        f[2 * i] = v.x;
        f[2 * i + 1] = v.y;
    }
}

// 16 values to e2m1 codes and their block's e4m3 scale under global scale g (nvfp4q: the checkpoint's rule).
__device__ __forceinline__ void quant16(const float (&f)[16], float g, uint8_t* codes, uint8_t* scale) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
    const nvfp4q::Scale sc = nvfp4q::block_scale(amax, g);
    uint32_t w[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 16; ++i) w[i / 8] |= nvfp4q::e2m1(f[i] * sc.mul) << (4 * (i % 8));
    *reinterpret_cast<uint2*>(codes) = make_uint2(w[0], w[1]);
    *scale = static_cast<uint8_t>(sc.sf8);
}

// Row r's 16-input block b: codes at codes[r][8b ..] (input 2j in byte j's low nibble), its scale at scales[r][b].
__global__ void __launch_bounds__(128)
    quant_rows(const __nv_bfloat16* __restrict__ x, int ldx, int M, int K, float g, uint8_t* __restrict__ codes,
               uint8_t* __restrict__ scales) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;  // one thread a block of 16
    if (i >= static_cast<long long>(M) * (K / 16)) return;
    const int row = static_cast<int>(i / (K / 16)), blk = static_cast<int>(i % (K / 16));
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx + blk * 16);
    float f[16];
    unpack8(src[0], *reinterpret_cast<float(*)[8]>(f));
    unpack8(src[1], *reinterpret_cast<float(*)[8]>(f + 8));
    quant16(f, g, codes + static_cast<size_t>(row) * (K / 2) + blk * 8, scales + static_cast<size_t>(row) * (K / 16) + blk);
}

// Pair p's SwiGLU over 16 inputs, bf16(bf16(silu(g)) * u) on bf16 g and u as the W4A16 epilogue rounds it, then
// quantized as quant_rows does under global scale g_out. Pairs of slot ``skip`` (the shared expert's) are left alone.
__global__ void __launch_bounds__(128)
    swiglu_quant(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up, int P, int N,
                 int slots, int skip, float g_out, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(P) * (N / 16)) return;
    const int p = static_cast<int>(i / (N / 16)), blk = static_cast<int>(i % (N / 16));
    if (p % slots == skip) return;
    const size_t at = static_cast<size_t>(p) * N + blk * 16;
    float gv[16], uv[16], f[16];
    unpack8(reinterpret_cast<const uint4*>(gate + at)[0], *reinterpret_cast<float(*)[8]>(gv));
    unpack8(reinterpret_cast<const uint4*>(gate + at)[1], *reinterpret_cast<float(*)[8]>(gv + 8));
    unpack8(reinterpret_cast<const uint4*>(up + at)[0], *reinterpret_cast<float(*)[8]>(uv));
    unpack8(reinterpret_cast<const uint4*>(up + at)[1], *reinterpret_cast<float(*)[8]>(uv + 8));
#pragma unroll
    for (int j = 0; j < 16; ++j) f[j] = bf(bf(gv[j] / (1.0f + expf(-gv[j]))) * uv[j]);
    quant16(f, g_out, codes + static_cast<size_t>(p) * (N / 2) + blk * 8, scales + static_cast<size_t>(p) * (N / 16) + blk);
}

constexpr int PM = 128, PN = 128, PSTAGES = 4;  // a CTA's rows (one plan item), columns, staged K steps

// One staged 64-input step: the item's rows (chunks swizzled for ldmatrix), two 64-column weight tiles, their scales.
struct PromptStage {
    uint4 a[PM][2];  // 32-byte rows
    uint32_t sa[PM];
    uint2 b[2][256];  // as packed: fragment order
    uint32_t sb[2][64];
};

// A block: a plan item (up to 128 pairs of one expert) by 128 columns, bf16 sums times the expert's alpha written at
// pair row ``member`` of out [pairs, N]. Pair p reads code row p / slots (slots > 0: rows hold tokens), else row p.
// Items of expert ``skip`` sort last in the plan, so the units stop before them.
__global__ void __launch_bounds__(256)
    grouped_prompt(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, int slots,
                   const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, const float* __restrict__ alpha,
                   int K, int N, const int* __restrict__ items, const int* __restrict__ counts,
                   const int* __restrict__ members, __nv_bfloat16* __restrict__ out, int skip) {
    __shared__ __align__(128) PromptStage st[PSTAGES];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    int routed = __ldg(counts);
    while (routed > 0 && __ldg(items + 3 * (routed - 1)) == skip) --routed;
    const int NB = N / 64, NT = (NB + 1) / 2, KG = K / 64, units = routed * NT;
    // loader roles: A row tid / 2 (16-byte half tid % 2) and its scales; weight tile tid / 128, 16 bytes tid % 128
    const int arow = tid >> 1, half = tid & 1, bt = tid >> 7, bq = tid & 127;
    // ldmatrix rows: lane l gives row (l % 8) + 8 ((l / 8) % 2) of chunk l / 16
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
    int u_e = 0, u_first = 0, u_cnt = 0, u_ct = 0;
    const uint8_t *a_src = nullptr, *sa_src = nullptr;
    const uint4 *b_src = nullptr, *sb_src = nullptr;
    auto load = [&](int stage, int kg) {
        PromptStage& p = st[stage];
        qmm_frag::cp16(&p.a[arow][mma4::chunk<mma4::A4>(arow, half)], a_src + kg * 32);
        if (!half) qmm_frag::cp4(&p.sa[arow], sa_src + kg * 4);
        qmm_frag::cp16(reinterpret_cast<uint4*>(p.b[bt]) + bq, b_src + kg * 128);
        if (bq < 16) qmm_frag::cp16(reinterpret_cast<uint4*>(p.sb[bt]) + bq, sb_src + kg * 16);
    };
    // a unit's item and sources, and its first steps in flight (always PSTAGES - 1 commit groups)
    auto stage_unit = [&](int unit) {
        const int it = unit / NT;
        u_ct = unit % NT;
        u_e = __ldg(items + 3 * it), u_first = __ldg(items + 3 * it + 1), u_cnt = __ldg(items + 3 * it + 2);
        const int pair = arow < u_cnt ? __ldg(members + u_first + arow) : 0;  // rows past the item read row 0, unused
        const size_t xr = slots ? pair / slots : pair;
        a_src = codes + xr * (K / 2) + half * 16;
        sa_src = xs + xr * (K / 16);
        const size_t tile = static_cast<size_t>(u_e) * NB + min(u_ct * 2 + bt, NB - 1);  // past N: the last, unread
        b_src = reinterpret_cast<const uint4*>(w) + tile * KG * 128 + bq;
        sb_src = reinterpret_cast<const uint4*>(ws) + tile * KG * 16 + bq;
#pragma unroll
        for (int s = 0; s < PSTAGES - 1; ++s) {
            if (s < KG) load(s, s);
            qmm_frag::commit();
        }
    };
    if (blockIdx.x < units) stage_unit(blockIdx.x);
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
        const int e = u_e, first = u_first, cnt = u_cnt, ct = u_ct;
        const bool cols = ct * PN + wn * 32 < N;  // a warp's 32 columns are all in or all past N
        float acc[4][4][4] = {};
        for (int step = 0; step < KG; ++step) {
            qmm_frag::wait<PSTAGES - 2>();
            __syncthreads();
            if (step + PSTAGES - 1 < KG) load((step + PSTAGES - 1) % PSTAGES, step + PSTAGES - 1);
            qmm_frag::commit();
            if (!cols) continue;
            const PromptStage& p = st[step % PSTAGES];
            uint2 b[4];
            uint32_t sb[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nt = (wn & 1) * 4 + j;
                b[j] = p.b[wn >> 1][nt * 32 + lane];
                sb[j] = p.sb[wn >> 1][nt * 8 + g];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = wm * 64 + i * 16;
                if (r0 >= cnt) break;
                uint32_t a[4];
                const int r = r0 + lrow;
                qmm_frag::ldmatrix4(a, &p.a[r][mma4::chunk<mma4::A4>(r, lchunk)]);
                const uint32_t sa = p.sa[r0 + g + (t & 1) * 8];
#pragma unroll
                for (int j = 0; j < 4; ++j) mma4::mma_fp4(acc[i][j], a, b[j].x, b[j].y, sa, sb[j]);
            }
        }
        __syncthreads();  // every warp is past the last stage: the next unit's first steps load under this epilogue
        if (unit + gridDim.x < units) stage_unit(unit + gridDim.x);
        if (!cols) continue;
        const float al = __ldg(alpha + e);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * 64 + i * 16 + g + h * 8;
                if (r >= cnt) continue;
                const size_t dst = static_cast<size_t>(__ldg(members + first + r)) * N;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = ct * PN + wn * 32 + j * 8 + 2 * t;
                    *reinterpret_cast<__nv_bfloat162*>(out + dst + col) =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * al, acc[i][j][2 * h + 1] * al);
                }
            }
        }
    }
}

}  // namespace

void ck_quant_rows_cuda(const at::Tensor& x, double g, at::Tensor& codes, at::Tensor& scales) {
    const int M = static_cast<int>(x.size(0)), K = static_cast<int>(x.size(1));
    const long long blocks = static_cast<long long>(M) * (K / 16);
    if (blocks == 0) return;
    quant_rows<<<static_cast<unsigned>((blocks + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), static_cast<int>(x.stride(0)), M, K,
        static_cast<float>(g), codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ck_swiglu_quant_cuda(const at::Tensor& gate, const at::Tensor& up, int64_t pairs, int64_t slots, int64_t skip,
                          double g, at::Tensor& codes, at::Tensor& scales) {
    const int N = static_cast<int>(gate.size(1));
    const long long blocks = pairs * (N / 16);
    if (blocks == 0) return;
    swiglu_quant<<<static_cast<unsigned>((blocks + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(up.data_ptr()),
        static_cast<int>(pairs), N, static_cast<int>(slots), static_cast<int>(skip), static_cast<float>(g),
        codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ck_experts_cuda(const at::Tensor& codes, const at::Tensor& xs, int64_t slots, const at::Tensor& w,
                     const at::Tensor& ws, const at::Tensor& alpha, int64_t K, int64_t N, const at::Tensor& items,
                     const at::Tensor& counts, const at::Tensor& members, at::Tensor& out, int64_t skip,
                     int64_t max_units) {
    static int per_sm = 0, sms = 0;
    if (per_sm == 0) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, grouped_prompt, 256, 0);
        sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        per_sm = per_sm < 1 ? 1 : per_sm;
    }
    const int64_t most = static_cast<int64_t>(per_sm) * sms;
    const int grid = static_cast<int>(max_units < most ? max_units : most);
    if (grid < 1) return;
    grouped_prompt<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        codes.data_ptr<uint8_t>(), xs.data_ptr<uint8_t>(), static_cast<int>(slots),
        reinterpret_cast<const uint32_t*>(w.data_ptr()), ws.data_ptr<uint8_t>(), alpha.data_ptr<float>(),
        static_cast<int>(K), static_cast<int>(N), items.data_ptr<int>(), counts.data_ptr<int>(),
        members.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), static_cast<int>(skip));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
