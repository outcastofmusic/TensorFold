#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void ck_quant_rows_cuda(const at::Tensor&, double, at::Tensor&, at::Tensor&);
void ck_swiglu_quant_cuda(const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t, double, at::Tensor&,
                          at::Tensor&);
void ck_experts_cuda(const at::Tensor&, const at::Tensor&, int64_t, const at::Tensor&, const at::Tensor&,
                     const at::Tensor&, int64_t, int64_t, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                     at::Tensor&, int64_t, int64_t);

static void bytes(const at::Tensor& t, int64_t numel, const char* what) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kByte && t.numel() >= numel, what);
}

// bf16 rows x (M, K) -> NVFP4 codes (M, K/2) and e4m3 scales (M, K/16) under global scale g (1 / input_scale).
void quant_rows(const at::Tensor& x, double g, at::Tensor codes, at::Tensor scales) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 &&
                x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && x.size(1) % 64 == 0,
                "x: (M, K) bf16 rows, 16-byte aligned, K a multiple of 64");
    bytes(codes, x.size(0) * x.size(1) / 2, "codes: uint8, (M, K/2)");
    bytes(scales, x.size(0) * x.size(1) / 16, "scales: uint8, (M, K/16)");
    c10::cuda::CUDAGuard guard(x.device());
    ck_quant_rows_cuda(x, g, codes, scales);
}

// gate, up (pairs, N) bf16 -> SwiGLU codes (pairs, N/2) and scales (pairs, N/16) under g; slot ``skip`` untouched.
void swiglu_quant(const at::Tensor& gate, const at::Tensor& up, int64_t pairs, int64_t slots, int64_t skip, double g,
                  at::Tensor codes, at::Tensor scales) {
    TORCH_CHECK(gate.is_cuda() && gate.is_contiguous() && gate.scalar_type() == at::kBFloat16 && gate.dim() == 2 &&
                up.sizes() == gate.sizes() && up.is_contiguous() && up.scalar_type() == at::kBFloat16 &&
                gate.size(1) % 64 == 0 && gate.size(0) >= pairs && slots > 0, "gate, up: (pairs, N) bf16, N % 64 == 0");
    bytes(codes, pairs * gate.size(1) / 2, "codes: uint8, (pairs, N/2)");
    bytes(scales, pairs * gate.size(1) / 16, "scales: uint8, (pairs, N/16)");
    c10::cuda::CUDAGuard guard(gate.device());
    ck_swiglu_quant_cuda(gate, up, pairs, slots, skip, g, codes, scales);
}

// out[member] (bf16, N a row) = alpha[e] * codes[member / slots or member] @ expert e's NVFP4 weights, per plan item.
// w: experts_ck.pack_words's int32 words, ws: pack_scales's bytes; K and N multiples of 64.
void experts(const at::Tensor& codes, const at::Tensor& xs, int64_t slots, const at::Tensor& w, const at::Tensor& ws,
             const at::Tensor& alpha, int64_t k, int64_t n, const at::Tensor& items, const at::Tensor& counts,
             const at::Tensor& members, at::Tensor out, int64_t skip, int64_t max_units) {
    TORCH_CHECK(k % 64 == 0 && n % 64 == 0, "K and N: multiples of 64");
    bytes(codes, 1, "codes: uint8");
    bytes(xs, 1, "xs: uint8");
    TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.scalar_type() == at::kInt && w.numel() % (n * k / 8) == 0,
                "w: int32 words [E, N/64, K/64, 8, 32, 2]");
    bytes(ws, w.numel() / 2, "ws: uint8 scales [E, N/64, K/64, 64, 4]");   // a scale byte a 16 inputs, 8 a word
    TORCH_CHECK(alpha.is_cuda() && alpha.scalar_type() == at::kFloat && alpha.numel() == w.numel() / (n * k / 8),
                "alpha: fp32, one an expert");
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.size(-1) == n,
                "out: (pairs, N) bf16");
    c10::cuda::CUDAGuard guard(codes.device());
    ck_experts_cuda(codes, xs, slots, w, ws, alpha, k, n, items, counts, members, out, skip, max_units);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quant_rows", &quant_rows);
    m.def("swiglu_quant", &swiglu_quant);
    m.def("experts", &experts);
}
