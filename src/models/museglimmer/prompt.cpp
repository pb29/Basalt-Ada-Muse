// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool native) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E);
    qg_ = c.take<float>(C * (2 * qd + 2 * kd)), qp_ = c.take<float>(C * qd), att_ = c.take<float>(C * qd);
    if (!native) {   // the NVFP4 route's activations and its cuBLAS workspace; a native pack never runs them
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd))), a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
        blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
    }
    wb_ = c.take<uint16_t>(g.draft.layers > 0 ? E * E : 0);   // the drafter's matrices (its fc blocks [E][E] the largest)
    zero_ = c.take<float>(1);
    if (native) {
        nq8_ = c.take<uint8_t>(basalt::prefill::mmq::q8_bytes((int64_t) C, (int64_t) std::max({E, qd, F})));
        ng_ = c.take<float>(C * F), nu_ = c.take<float>(C * F);   // the MLP's gate and up rows, fp32
        nbounds_ = c.take<int32_t>(2), niota_ = c.take<int32_t>((int64_t) C + 128);   // the bounds and MMQ's row map
    }
    if (g.draft.layers > 0) dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
}

uint64_t PromptPath::bytes(const Geometry& g, bool native) {
    PromptPath p;
    Carve c;
    p.layout(c, g, native);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (m.geo().draft.layers > 0 && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    int dev = 0;
    cudaGetDevice(&dev);
    if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
        main_bits_ = std::make_unique<MainCardBlas>();
        if (!main_bits_->init(m.device(), err)) return false;
        if (m.has_drafter()) {
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
    }
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    return unpark(err);
}

void PromptPath::park() {
    if (!base_) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool native = m_->pack().native;
    Carve c;
    layout(c, m_->geo(), native);
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), native);
    cudaMemset(zero_, 0, sizeof(float));
    last_bounds_ = -1;   // the fresh nbounds_ holds nothing yet
    if (native) {
        if (!mmq_own_) mmq_own_ = std::make_unique<basalt::prefill::mmq::Context>();
        basalt::prefill::mmq::iota(niota_, (int64_t) kChunk + 128, nullptr);   // MMQ's identity row map (its tile reads on)
    }
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m.embedding();
    if (m.pack().native) {   // the GGUF rows gathered to tmp, then their weightless RMS — llama.cpp's embd_norm (body_native's order)
        bk::iq_embed_rows(em.type, em.w, bk::iq_row_bytes(em.type, g.n_embd), io_, rows, g.n_embd, tmp_, st);
        kernels::rms_norm_rows(tmp_, nullptr, x_, (int64_t) rows, (int64_t) g.n_embd, g.rms_eps, st);
    } else
        embed_rows(em.w, em.scale, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const uint16_t* wb = wb_;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

// [native] one product's row bounds {0, rows} on the card — cached: a chunk's rows run every layer's products.
void PromptPath::set_bounds(int rows, cudaStream_t st) {
    if (last_bounds_ == rows) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(nbounds_, b, sizeof(b), cudaMemcpyHostToDevice, st);
    last_bounds_ = rows;
}

// [native] the q8_1 image of x ([rows][cols], contiguous) for weights of `type`: the image's scale layout follows the
// weight type's kernel, so a product quantizes against its own matrix's type (the i-quants and Q4_K read it apart).
void PromptPath::nquant(const float* x, int type, int64_t cols, int rows, cudaStream_t st) {
    basalt::prefill::mmq::quantize(x, nullptr, nq8_, type, cols, cols, rows, st);
}

// [native] y [rows][ld] = the image in nq8() times w through MMQ (the weights stay quantized on int8 tensor cores);
// its tiles readied at the shape's first product.
void PromptPath::nproduct(const Mat& w, float* y, int64_t ld, int rows, cudaStream_t st) {
    if (rows <= 0) return;
    const std::pair<int, int64_t> shape{w.type, w.rows};
    if (std::find(mmq_loaded_.begin(), mmq_loaded_.end(), shape) == mmq_loaded_.end()) {
        if (!basalt::prefill::mmq::fits(w.type, w.rows))
            throw std::runtime_error("museglimmer prompt: no MMQ tile fits type " + std::to_string(w.type) + " with " +
                                     std::to_string(w.rows) + " rows on this card");
        basalt::prefill::mmq::load(w.type, w.rows);
        mmq_loaded_.emplace_back(shape);
    }
    set_bounds(rows, st);
    basalt::prefill::mmq::Product p;
    p.w = w.w;
    p.type = w.type;
    p.w_rows = w.rows;
    p.w_cols = w.K;
    p.expert_bytes = basalt::prefill::mmq::matrix_bytes(w.type, w.rows, w.K);
    p.n = 1;
    p.xq = nq8_;
    p.bounds = nbounds_;
    p.ids = niota_;
    p.total_rows = rows;
    p.max_rows = rows;
    p.dst = y;
    p.ld_dst = ld;
    mmq_own_->run(p, st);
}

void PromptPath::pace_begin(int l, int rows, bool paced, cudaStream_t st) {
    if (!paced || l % 4 != 0) return;
    const int i = l / 4;
    if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
    model::beside_take(((int64_t) rows * std::min(4, m_->geo().n_layers - l) + m_->geo().n_layers - 1) / m_->geo().n_layers);
}

void PromptPath::pace_end(int l, int l1, bool paced, cudaStream_t st) {
    if (paced && (l % 4 == 3 || l + 1 == l1)) cudaEventRecord(pace_[(l / 4) % 2], st);
}

// A native pack's chunk: forward()'s arithmetic over the GGML matrices — every product against one q8_1 image of fp32
// rows. The attention's four projections run apart into qg_'s contiguous slices (decode's layout: [C][qd] q and gate,
// [C][kd] k and v; Prep and AttnPrompt read them by their strides), the MLP's gate and up apart, their SwiGLU quantized
// straight into the down product's input. The image is re-quantized only when a product's weight type or its source rows
// change under it (the generation counts those changes).
void PromptPath::forward_native(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                                cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, F = g.n_ff;
    float* buf_q = qg_;
    float* buf_gate = qg_ + (size_t) kChunk * qd;
    float* buf_k = qg_ + 2 * (size_t) kChunk * qd;
    float* buf_v = buf_k + (size_t) kChunk * kd;
    // the image's state: its source, type and width, against a generation bumped wherever rows it read change under it
    const float* img_src = nullptr;
    int img_type = -1, img_cols = 0, img_gen = 0, have_gen = -1;
    auto nq_img = [&](const float* x, int type, int64_t cols) {
        if (x == img_src && type == img_type && cols == img_cols && have_gen == img_gen) return;
        nquant(x, type, cols, rows, st);
        img_src = x, img_type = type, img_cols = cols, have_gen = img_gen;
    };
    // a layer's attention input: the residual normed into tmp_ (the o product rewrites it once read)
    const auto attn_input = [&](int l) {
        bk::rms_norm_rows(x_, m.layer(l).attn_norm, rows, E, g.rms_eps, tmp_, st);
        ++img_gen;
    };
    if (l0 == 0) attn_input(0);
    for (int l = l0; l < l1; ++l) {
        pace_begin(l, rows, paced, st);
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        nq_img(tmp_, w.nq.type, E);
        nproduct(w.nq, buf_q, qd, rows, st);
        nq_img(tmp_, w.ngate.type, E);
        nproduct(w.ngate, buf_gate, qd, rows, st);
        nq_img(tmp_, w.nk.type, E);
        nproduct(w.nk, buf_k, kd, rows, st);
        nq_img(tmp_, w.nv.type, E);
        nproduct(w.nv, buf_v, kd, rows, st);
        Prep p;
        p.q = buf_q, p.k = buf_k, p.v = buf_v, p.ldq = qd, p.ldk = kd, p.ldv = kd, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.kv_type();
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = buf_gate, a.ld_gate = qd, a.sh = s, a.kv_type = m.kv_type(), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        nq_img(att_, w.o.type, qd);
        nproduct(w.o, tmp_, E, rows, st);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        // the MLP: the residual normed into tmp_ (add_norm has read it), gate and up against one image, their SwiGLU
        // quantized straight into the down product's input — plain silu, unclamped (the model's activation)
        bk::rms_norm_rows(x_, w.ffn_norm, rows, E, g.rms_eps, tmp_, st);
        ++img_gen;
        nq_img(tmp_, w.gate.type, E);
        nproduct(w.gate, ng_, F, rows, st);
        nq_img(tmp_, w.up.type, E);
        nproduct(w.up, nu_, F, rows, st);
        basalt::prefill::mmq::swiglu_clamped_quantize(ng_, nu_, nq8_, w.down.type, rows, F, 0.f, st, nullptr, /*exact_exp=*/true);
        ++img_gen;   // the image now holds the SwiGLU's rows, not tmp_'s
        nproduct(w.down, mlp_, E, rows, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        pace_end(l, l1, paced, st);
    }
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    if (m_->pack().native) return forward_native(l0, l1, rows, pos0, pos, caches, st, paced);
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) { fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st); };
    if (l0 == 0) attn_input(0);
    for (int l = l0; l < l1; ++l) {
        pace_begin(l, rows, paced, st);
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        // the attention's products W4A4: their inputs (the normed residual, from the layer before; the gated attention)
        // rounded to NVFP4 with per-token scales
        fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.kv_type();
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.kv_type(), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
        fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        // the MLP W4A4 as the release's recipe runs it: its input and the SwiGLU rounded to NVFP4 with the release's
        // static activation scales, gate and up in one product, their SwiGLU in fp32 rounded once
        fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
        fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
        fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        pace_end(l, l1, paced, st);
    }
}

}  // namespace basalt::models::museglimmer
