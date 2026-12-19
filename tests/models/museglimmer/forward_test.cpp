// tests/models/museglimmer/forward_test.cpp - the text model end to end on a pack: the greedy tokens of a short prompt
// as Meta's weights in float pick them, and the same logits bits when the window is run again. Needs a Muse Glimmer pack
// (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. Cases follow PierpaoloPernici's community
// port.
#include "models/museglimmer/adapter.hpp"

#include "basalt/core/model_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // diag: a crash loses no line — the last printed line is where it died
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    std::string pack;
    bool long_mode = false;   // chunk-read vs window-stepping agreement on a prompt longer than one decode window
    bool sweep = false;       // --long's trajectory mode: window stepping alone, printing each step's pick against llama.cpp's prefix ground truth
    bool fp16 = false;        // --long's dtype control: the default fp16 KV instead of int8 (one session fits at a smaller reserve)
    for (int i = 1; i < argc; ++i) {   // flags may come in any order: the first non-flag argument is the pack path
        if (argv[i][0] != '-') pack = argv[i];
        long_mode |= std::string(argv[i]) == "--long";
        sweep |= std::string(argv[i]) == "--sweep";
        fp16 |= std::string(argv[i]) == "--fp16";
    }
    if (pack.empty() && env) pack = env;
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;             // the model's context floor is 1024
    req.sessions = long_mode && !sweep ? 2 : 1;   // --long reads one prompt twice: a chunk and window-by-window, on separate sessions; --sweep steps on one
    if (long_mode && !fp16) {                            // two slots' fp16 KV at ctx-1024 exceeds this card's headroom over the weights: int8 KV + a smaller reserve fits it (--sweep alone fits with room to spare)
        req.kv = "int8";
        req.vram_reserve_mib = 512;
        req.vram_reserve_given = true;
    } else if (long_mode && fp16) {                      // one slot's fp16 KV at ctx-1024 needs ~1875 MiB over the weights: the default 1024 reserve leaves too little, so ask for less
        req.vram_reserve_mib = 256;
        req.vram_reserve_given = true;
    }
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    model::ModelSession& s = *started.sessions.front();
    if (const model::Result e = s.prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        return 1;
    }
    const int64_t nv = started.model->desc().n_vocab;
    if (long_mode) {   // --long: a prompt longer than one decode window, read as a chunk and row by row — the two reads must agree
        // BOS + "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is"; ids round-tripped through tools/tokenizer.py
        const int32_t ids[20] = {200000, 954, 7963, 323, 11698, 373, 13796, 26, 589, 7963, 323, 19584, 373,
                                 20589, 26, 589, 7963, 323, 26049, 373};
        if (started.sessions.size() < (sweep ? 1 : 2)) {
            std::printf("skip: %s and the pack gave %zu\n", sweep ? "--sweep needs one session" : "--long needs two sessions", started.sessions.size());
            return 77;
        }
        model::ModelSession& sa = *started.sessions[0];   // one chunk read (PromptPath::chunk, n=19 > kRows)
        if (!sweep) {                               // the trajectory mode steps on session 0 alone; session 1 never touches the prompt path
            if (const model::Result e = started.sessions[1]->prepare(); !e.ok()) {
                std::fprintf(stderr, "session: %s\n", e.message.c_str());
                return 1;
            }
        }
        auto show = [&](const char* tag, int32_t pick, const std::vector<float>& lg) {
            float mx = -INFINITY, mn = INFINITY, sum = 0.f;
            bool nan = false;
            for (float v : lg) {
                if (std::isnan(v)) nan = true;
                mx = std::fmax(mx, v);
                mn = std::fmin(mn, v);
                sum += std::isfinite(v) ? v : 0.f;
            }
            std::vector<size_t> idx(lg.size());
            for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
            const size_t k = std::min<size_t>(5, idx.size());
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](size_t a, size_t b) { return lg[a] > lg[b]; });
            std::printf("%s pick %d nan=%d max %.6g min %.6g mean %.6g |", tag, pick, (int) nan, mx, mn, sum / (float) lg.size());
            for (size_t i = 0; i < k; ++i) std::printf(" %zu:%.4g", idx[i], lg[idx[i]]);
            std::printf("\n");
        };
        if (sweep) {   // the trajectory: window stepping alone, each step's pick printed to compare against llama.cpp's per-prefix ground truth
            std::printf("long: window-stepping 20 rows, per-step picks...\n");
            int32_t pick = -1;
            std::vector<float> lg((size_t) nv);
            for (int i = 0; i < 20; ++i) {
                model::DecodeRequest r;
                r.tokens = ids + i, r.n_tokens = 1, r.pos = i, r.next_token = &pick;
                r.logits = lg.data();   // diag30: every step's top-5 — the diverging steps' distribution shape vs llama's lp
                if (const model::Result e = sa.decode_window(r); !e.ok()) {
                    std::fprintf(stderr, "decode at %d: %s\n", i, e.message.c_str());
                    return 1;
                }
                std::printf("step %2d: in %6d pick %6d\n", i, ids[i], pick);
                {
                    std::vector<size_t> ix(lg.size());
                    for (size_t j = 0; j < ix.size(); ++j) ix[j] = j;
                    const size_t k5 = std::min<size_t>(5, ix.size());
                    std::partial_sort(ix.begin(), ix.begin() + k5, ix.end(), [&](size_t a, size_t b) { return lg[a] > lg[b]; });
                    float mx = -INFINITY;
                    for (float v : lg) mx = std::fmax(mx, v);
                    std::printf("  top5:");
                    for (size_t j = 0; j < k5; ++j) std::printf(" %zu:%.4g", ix[j], lg[ix[j]]);
                    std::printf("  max %.4g\n", mx);
                }
            }
            show("stepped", pick, lg);
            bool sane = true;
            for (float v : lg) sane &= std::isfinite(v);
            check(sane, "the read's logits are finite");
            std::printf("%s\n", g_failures ? "FAILED" : "all ok");
            return g_failures ? 1 : 0;
        }
        model::PrefillRequest pr;   // all but the last token: one read of 19 rows goes through the prompt path
        pr.tokens = ids;
        pr.n_tokens = 19;
        pr.pos = 0;
        std::printf("long: prefill_chunk of 19 rows...\n");
        if (const model::Result e = sa.prefill_chunk(pr); !e.ok()) {
            std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
            return 1;
        }
        int32_t pickA = -1;
        std::vector<float> lgA((size_t) nv);
        model::DecodeRequest da;
        da.tokens = ids + 19, da.n_tokens = 1, da.pos = 19, da.next_token = &pickA, da.logits = lgA.data();
        if (const model::Result e = sa.decode_window(da); !e.ok()) {
            std::fprintf(stderr, "decode A: %s\n", e.message.c_str());
            return 1;
        }
        std::printf("long: window-stepping 20 rows...\n");
        int32_t pickB = -1;
        std::vector<float> lgB((size_t) nv);
        for (int i = 0; i < 20; ++i) {
            model::DecodeRequest r;
            r.tokens = ids + i, r.n_tokens = 1, r.pos = i, r.next_token = &pickB;
            if (i == 19) r.logits = lgB.data();
            if (const model::Result e = started.sessions[1]->decode_window(r); !e.ok()) {
                std::fprintf(stderr, "decode B at %d: %s\n", i, e.message.c_str());
                return 1;
            }
        }
        show("chunk  ", pickA, lgA);
        show("stepped", pickB, lgB);
        double worst = 0.f, mean = 0.f;
        for (size_t i = 0; i < lgA.size(); ++i) {
            const double d = std::fabs((double) lgA[i] - lgB[i]);
            worst = std::fmax(worst, d);
            mean += d;
        }
        mean /= (double) lgA.size();
        std::printf("logit |chunk-stepped|: max %.6g mean %.6g\n", worst, mean);
        check(pickA == pickB, "the chunk read and the window stepping pick the same token");
        bool sane = true;
        for (float v : lgA) sane &= std::isfinite(v);
        for (float v : lgB) sane &= std::isfinite(v);
        check(sane, "both reads' logits are finite");
        std::printf("%s\n", g_failures ? "FAILED" : "all ok");
        return g_failures ? 1 : 0;
    }
    // "The capital of France is": the float reference picks " Paris", then ".", " The", " capital"
    const int32_t body[5] = {954, 7963, 323, 11698, 373};
    bool bos = false;   // llama.cpp's ground-truth run prepends the GGUF metadata's add_bos_token (200000); --bos matches that input exactly
    for (int i = 1; i < argc; ++i) bos |= std::string(argv[i]) == "--bos";
    const int n = 5 + (bos ? 1 : 0);
    int32_t prompt[6];
    if (bos) prompt[0] = 200000;
    for (int i = 0; i < 5; ++i) prompt[(bos ? 1 : 0) + i] = body[i];
    const auto window = [&](const int32_t* tokens, int n, int64_t pos, int32_t& next, std::vector<float>* logits) {
        model::DecodeRequest r;
        r.tokens = tokens, r.n_tokens = n, r.pos = pos, r.next_token = &next;
        if (logits) logits->resize((size_t) nv), r.logits = logits->data();
        if (const model::Result e = s.decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    int32_t next = -1;
    std::vector<float> first, again;
    bool seq = false;   // diag12: the prompt token by token, one row per call — no multi-row window anywhere
    for (int i = 1; i < argc; ++i) seq |= std::string(argv[i]) == "--seq";
    if (seq) {
        for (int i = 0; i < n; ++i) {
            int32_t n2 = -1;
            window(&prompt[i], 1, i, n2, i == n - 1 ? &first : nullptr);
            std::printf("seq pos %d: pick %d\n", i, n2);
            next = n2;
        }
    } else {
        window(prompt, n, 0, next, &first);
    }
    {   // what the window's logits actually hold: a wrong pick is drift when they look sane, structure when they do not
        float mx = -INFINITY, mn = INFINITY, sum = 0.f;
        bool nan = false;
        for (float v : first) {
            if (std::isnan(v)) nan = true;
            mx = std::fmax(mx, v);
            mn = std::fmin(mn, v);
            sum += std::isfinite(v) ? v : 0.f;
        }
        std::vector<size_t> idx(first.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
        const size_t k = std::min<size_t>(5, idx.size());
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](size_t a, size_t b) { return first[a] > first[b]; });
        std::printf("logits: pick %d nan=%d max %.6g min %.6g mean %.6g\n", next, (int) nan, mx, mn, sum / (float) first.size());
        for (size_t i = 0; i < k; ++i) std::printf("  top%zu: %zu  %.6g\n", i + 1, idx[i], first[idx[i]]);
        // llama.cpp's greedy continuations on the same GGUF: chat-template "[Start thinking…" = 71,5321; raw completion " Paris. The capital" = 13796,26,589,7963 — where do they rank here?
        for (int32_t want : {71, 5321, 13796, 26, 589, 7963}) {
            if ((size_t) want >= first.size()) continue;
            int rank = 0;
            for (float v : first) rank += v > first[(size_t) want];
            std::printf("truth %d: score %.6g rank %d\n", want, first[(size_t) want], rank);
        }
    }
    check(next == 13796, "the prompt's last row picks 13796 (Paris)");
    const int32_t want[3] = {26, 589, 7963};
    std::vector<int32_t> picks{next};   // what the engine actually picked, step by step (the oracle above is Meta's float reference)
    int32_t tok = next;
    for (int i = 0; i < 3; ++i) {
        std::vector<float> lg((size_t) nv);   // diag: each continuation window's logits — a collapse-flat top-k says structural, a near-miss says drift
        int32_t n2 = -1;
        window(&tok, 1, n + i, n2, &lg);
        check(n2 == want[i], "token " + std::to_string(i + 2) + " is " + std::to_string(want[i]));
        {
            std::vector<size_t> idx(lg.size());
            for (size_t j = 0; j < idx.size(); ++j) idx[j] = j;
            const size_t k = std::min<size_t>(5, idx.size());
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](size_t a, size_t b) { return lg[a] > lg[b]; });
            int rank = 0;
            for (float v : lg) rank += v > lg[(size_t) want[i]];
            std::printf("cont %d: pick %d top:", i + 2, n2);
            for (size_t j = 0; j < k; ++j) std::printf(" %zu:%.6g", idx[j], lg[idx[j]]);
            std::printf(" | want %d score %.6g rank %d\n", want[i], lg[(size_t) want[i]], rank);
        }
        picks.push_back(n2);
        tok = n2;
    }
    std::printf("actual picks:");
    for (int32_t p : picks) std::printf(" %d", p);
    std::printf("\n");
    int32_t n3 = -1;
    if (!seq) {   // the determinism re-run replays a shape --seq never ran
        window(prompt, n, 0, n3, &again);
        check(n3 == next && std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0,
              "the window again from position 0: the same logits bits");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
