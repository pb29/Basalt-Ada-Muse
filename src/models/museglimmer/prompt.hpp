// src/models/museglimmer/prompt.hpp - the prompt path of Muse Glimmer: a read of more rows than a decode window runs in
// chunks of up to kChunk rows, each one forward over chunk-wide row buffers. Every product is W4A4 on the FP4 block-scaled
// tensor cores (prefill/fp4_dense.hpp) against the release's NVFP4 weights: the attention's activations rounded to NVFP4
// with per-token scales, the MLP's with the release's static input scales as the release's recipe runs it (decode stays
// A16); the attention runs flash style over the caches (attn_prompt); the rest are the decode forward's kernels over all
// the rows. A chunk leaves the caches as decode windows of the same tokens would: a window layer's ring holds the
// window and a chunk, so the chunk's keys go straight to their cells.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"   // the MMQ launch context (native packs' prompt products)
#include "models/museglimmer/split_blas.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;
struct Geometry;
struct DraftState;
struct Mat;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const MuseGlimmerModel& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g`; `native`: a GGUF-source pack's MMQ route's buffers.
    static uint64_t bytes(const Geometry& g, bool native = false);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight. `l1` (>= 0): only layers 0 .. l1 - 1 (a split's main card).
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false,
               int l1 = -1);
    /// [vision] A picture's rows in place of embedded tokens: `rows` fp32 [n][n_embd] (host memory, staged before the call
    /// returns; the projector's rows enter the residual stream as they are) at positions pos0.., at most kChunk and not past
    /// the next multiple of kChunk, through every layer as chunk() runs them (`l1` >= 0: layers 0 .. l1 - 1).
    void picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1 = -1);
    /// The positions pos0 .. pos0 + rows - 1 on the card for forward() (staged before the call returns), queued on `st`.
    const int32_t* positions(int rows, int64_t pos0, cudaStream_t st);
    /// [vision] The buffers go back to the driver while a request's pictures are encoded (park) and come back after
    /// (unpark: false when the card no longer has their room). Nothing may run a chunk between the two.
    void park();
    bool unpark(std::string& err);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// The drafter's view of a chunk: tap j is the residual after layer kTapLayers[j] (Session::drafter_tap), through its
    /// block of fc into the chunk's tap sum (drafter.cpp). A no-op without a drafter.
    /// On a split's later card the tap's rows go to the main card's path (taps_to) and its block runs there, in j order.
    void drafter_tap(int j, const float* x, int rows, cudaStream_t st);
    /// [split] A later card's taps: into the main card's path `main` (its x_rows() as their staging) on `main_st`.
    void taps_to(PromptPath* main, cudaStream_t main_st) { main_ = main, main_st_ = main_st; }
    /// The last chunk's rows (its tap sum) into a session's drafter rings at pos0 .. (drafter.cpp).
    void draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st);
    /// Layers l0 .. l1 - 1 of a chunk of `rows` rows at positions `pos` (device, pos0..). l0 == 0: from the embedded rows
    /// in x_rows(); l0 > 0: the caller has written x_rows() (the residual) and a4_rows(), gs_rows() (layer l0's attention
    /// input). After it, x_rows() holds the residual and, l1 < n_layers, a4_rows(), gs_rows() layer l1's attention input.
    void forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st,
                 bool paced);
    float* x_rows() const { return x_; }       ///< the residual rows [kChunk][E] (fp32)
    void* a4_rows() const { return a4_; }      ///< a product's input rows as NVFP4 (fp4_dense::act_bytes(rows, cols))
    float* gs_rows() const { return gs_; }     ///< and their token scales [kChunk]

private:
    struct Carve;
    void layout(Carve& c, const Geometry& g, bool native = false);
    /// [paced] a layer's slice start: the previous slice's event, if any, and the take for this slice's rows.
    void pace_begin(int l, int rows, bool paced, cudaStream_t st);
    /// [paced] a layer's slice end: record this slice's event when the slice closes.
    void pace_end(int l, int l1, bool paced, cudaStream_t st);
    /// [drafter] y [rows][ld] = act (bf16 [rows][w.K]) times w (NVFP4, its values written out as bf16), on the BF16 tensor
    /// cores.
    void product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st);
    /// [native] one product's row bounds {0, rows} on the card (cached: a chunk's rows run every layer's products).
    void set_bounds(int rows, cudaStream_t st);
    /// [native] y [rows][ld] = the q8_1 image in nq8() times w's [w.rows][w.K] GGML blocks through MMQ (the weights stay
    /// quantized on int8 tensor cores); its tiles readied at the shape's first product.
    void nproduct(const Mat& w, float* y, int64_t ld, int rows, cudaStream_t st);
    /// [native] the q8_1 image of `x` ([rows][cols], `ld` floats apart) for weights of `type` into nq8(); a type whose
    /// layout differs from `have` rewrites it (the image's scale layout follows the weight type's kernel).
    void nquant(const float* x, int type, int64_t cols, int rows, cudaStream_t st);
    /// [native] forward()'s chunk over the GGML matrices: the same arithmetic, every product against one q8_1 image.
    void forward_native(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                        cudaStream_t st, bool paced);

    const MuseGlimmerModel* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr;     // [C][E]
    float *qg_ = nullptr, *qp_ = nullptr, *att_ = nullptr;      // [C][qgkv rows], [C][n_head hd] x 2
    void* a4_ = nullptr;                                        // a product's FP4 input [C][max(n_embd, qd)]
    float* gs_ = nullptr;                                       // and its token scales [C]
    void* a4d_ = nullptr;                                       // the SwiGLU as the down product's FP4 input [C][n_ff]
    float* gsd_ = nullptr;                                      // and its token scales [C]
    uint16_t* wb_ = nullptr;                                    // product's (the drafter's matrices)
    static constexpr size_t kBlasWorkspace = 32u << 20;
    void* blas_ = nullptr;                                      // cublasHandle_t
    std::unique_ptr<MainCardBlas> main_bits_;                   // [split] on a later card: the main card's algorithms
    PromptPath* main_ = nullptr;                                // [split] on a later card: the main card's path, its taps' home
    cudaStream_t main_st_ = nullptr;
    cudaEvent_t tap_sent_ = nullptr, tap_used_ = nullptr;       // a tap's rows on the main card, and taken there
    void* blas_ws_ = nullptr;
    // [native] the MMQ route: one q8_1 image of the widest input at a time (the products run in order on one stream),
    // gate/up's fp32 rows, the product bounds and their identity row map, the launch context and its readied shapes
    void* nq8_ = nullptr;                                       // mmq::q8_bytes(kChunk, max(n_embd, qd, n_ff))
    float *ng_ = nullptr, *nu_ = nullptr;                       // [kChunk][n_ff]
    int32_t* nbounds_ = nullptr;                                // one product's {0, rows}
    int32_t* niota_ = nullptr;                                  // dst[i] = i for kChunk + the tile's over-read (128)
    int last_bounds_ = -1;                                      // nbounds_'s current rows (-1: unset)
    std::vector<std::pair<int, int64_t>> mmq_loaded_;           // (type, w_rows) readied by load()
    std::unique_ptr<basalt::prefill::mmq::Context> mmq_own_;
    float* zero_ = nullptr;                                     // the products' beta
    float* dacc_ = nullptr;                                     // with a drafter: the chunk's tap sum [C][E]
    void* dact_ = nullptr;                                      // and its bf16 rows [C][E] (a tap's, then the context's)
    int32_t* cpos_ = nullptr;                                   // and the rows' positions [C][3]
    int32_t* cpos_h_ = nullptr;                                 // (pinned staging)
    cudaEvent_t pace_[2] = {};         // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
};

}  // namespace basalt::models::museglimmer
