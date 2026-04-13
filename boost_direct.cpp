/**
 * boost_direct.cpp — Zero-HTTP speculative decoding: NPU + GPU in one process
 *
 * FLM (NPU draft) is linked normally.
 * llama.cpp (GPU verifier) is loaded via dlopen(RTLD_LOCAL) to isolate ggml symbols.
 *
 * Build (inside FLM container):
 *   g++ -std=c++20 -O2 -mavx -mavx2 \
 *     -DDISABLE_ABI_CHECK=1 -D__FLM_VERSION__='"0.9.38"' -D__NPU_VERSION__='"2"' -fPIC \
 *     -o boost_direct boost_direct.cpp \
 *     -I flm-src/include -I flm-src/common -I flm-src/server \
 *     -I flm-src/runner -I flm-src/pull -I /opt/xilinx/xrt/include \
 *     -I llama-inc \
 *     -L . -L /opt/fastflowlm/lib -Wl,--no-as-needed \
 *     -lflm_shared -lxrt_coreutil -lcurl -lboost_program_options -lreadline -ldl -lpthread \
 *     -Wl,-rpath,.:/opt/fastflowlm/lib
 */

// llama.h included for type definitions only — NOT linked, loaded via dlopen
#include "llama.h"
#include <vector>
#include <dlfcn.h>

// FLM headers (linked normally)
#include "AutoModel/all_models.hpp"
#include "model_list.hpp"

#include <cmath>
#include <cstdio>
#include <chrono>
#include <string>
#include <sstream>
#include <algorithm>

using Clock = std::chrono::high_resolution_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ═══════════════════════════════════════════════════════════════════════
// llama.cpp API loaded via dlopen — zero link-time dependency
// ═══════════════════════════════════════════════════════════════════════

struct LlamaAPI {
    void *handle = nullptr;

    // Function pointers matching llama.h signatures
    decltype(&llama_model_default_params)    model_default_params;
    decltype(&llama_context_default_params)  context_default_params;
    decltype(&llama_model_load_from_file)    model_load;
    decltype(&llama_model_free)              model_free;
    decltype(&llama_init_from_model)         init_from_model;
    decltype(&llama_free)                    ctx_free;
    decltype(&llama_model_get_vocab)         get_vocab;
    decltype(&llama_vocab_n_tokens)          vocab_n_tokens;
    decltype(&llama_vocab_is_eog)            vocab_is_eog;
    decltype(&llama_tokenize)                tokenize;
    decltype(&llama_token_to_piece)          token_to_piece;
    decltype(&llama_batch_init)              batch_init;
    decltype(&llama_batch_free)              batch_free;
    decltype(&llama_decode)                  decode;
    decltype(&llama_get_logits_ith)          get_logits_ith;
    decltype(&llama_get_memory)              get_memory;
    decltype(&llama_memory_clear)            memory_clear;

    bool load(const char *lib_path) {
        // Pre-load ggml backends with RTLD_GLOBAL so llama.cpp can find them
        // when it does its own internal dlopen for backends.
        // These don't conflict with FLM (FLM doesn't use ggml).
        std::string dir = lib_path;
        dir = dir.substr(0, dir.rfind('/') + 1);
        for (const char *backend : {"libggml-base.so", "libggml.so", "libggml-cpu.so", "libggml-vulkan.so"}) {
            std::string path = dir + backend;
            void *bh = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
            if (bh) fprintf(stderr, "  pre-loaded %s\n", backend);
        }

        // RTLD_GLOBAL so llama.cpp's internal dlopen for backends can resolve symbols.
        // FLM doesn't use ggml so there's no actual symbol conflict —
        // the heap corruption was from libcommon.a's static initializers, not from ggml.
        handle = dlopen(lib_path, RTLD_NOW | RTLD_GLOBAL);
        if (!handle) { fprintf(stderr, "dlopen: %s\n", dlerror()); return false; }

        #define LOAD(name) name = (decltype(name))dlsym(handle, #name); \
            if (!name) { fprintf(stderr, "dlsym(%s): %s\n", #name, dlerror()); return false; }

        // llama_ prefixed names in the .so
        #define LOADL(field, sym) field = (decltype(field))dlsym(handle, sym); \
            if (!field) { fprintf(stderr, "dlsym(%s): %s\n", sym, dlerror()); return false; }

        LOADL(model_default_params,   "llama_model_default_params");
        LOADL(context_default_params, "llama_context_default_params");
        LOADL(model_load,             "llama_model_load_from_file");
        LOADL(model_free,             "llama_model_free");
        LOADL(init_from_model,        "llama_init_from_model");
        LOADL(ctx_free,               "llama_free");
        LOADL(get_vocab,              "llama_model_get_vocab");
        LOADL(vocab_n_tokens,         "llama_vocab_n_tokens");
        LOADL(vocab_is_eog,           "llama_vocab_is_eog");
        LOADL(tokenize,               "llama_tokenize");
        LOADL(token_to_piece,         "llama_token_to_piece");
        LOADL(batch_init,             "llama_batch_init");
        LOADL(batch_free,             "llama_batch_free");
        LOADL(decode,                 "llama_decode");
        LOADL(get_logits_ith,         "llama_get_logits_ith");
        LOADL(get_memory,             "llama_get_memory");
        LOADL(memory_clear,           "llama_memory_clear");

        #undef LOAD
        #undef LOADL
        return true;
    }

    ~LlamaAPI() { if (handle) dlclose(handle); }
};

// ═══════════════════════════════════════════════════════════════════════
// GPU Verifier wrapping the dlopen'd API
// ═══════════════════════════════════════════════════════════════════════

struct Verifier {
    LlamaAPI          &api;
    llama_model       *model = nullptr;
    llama_context     *ctx   = nullptr;
    const llama_vocab *vocab = nullptr;
    int n_vocab = 0;

    Verifier(LlamaAPI &a) : api(a) {}

    void load(const char *path, int n_ctx, int n_gpu) {
        auto mp = api.model_default_params();
        mp.n_gpu_layers = n_gpu;
        model = api.model_load(path, mp);
        if (!model) throw std::runtime_error("Failed to load verifier");
        auto cp = api.context_default_params();
        cp.n_ctx = n_ctx; cp.n_batch = n_ctx;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        ctx = api.init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("Failed to create context");
        vocab = api.get_vocab(model);
        n_vocab = api.vocab_n_tokens(vocab);
    }

    std::vector<llama_token> tokenize(const std::string &text) {
        int n_max = text.size() + 64;
        std::vector<llama_token> toks(n_max);
        int n = api.tokenize(vocab, text.c_str(), text.size(), toks.data(), n_max, false, true);
        if (n < 0) { toks.resize(-n); n = api.tokenize(vocab, text.c_str(), text.size(), toks.data(), -n, false, true); }
        toks.resize(n);
        return toks;
    }

    std::string detokenize(llama_token t) {
        char buf[256];
        int n = api.token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        return n > 0 ? std::string(buf, n) : "";
    }

    void batch_add(llama_batch &b, llama_token id, llama_pos pos, int seq, bool logits) {
        b.token[b.n_tokens] = id;
        b.pos[b.n_tokens] = pos;
        b.n_seq_id[b.n_tokens] = 1;
        b.seq_id[b.n_tokens][0] = seq;
        b.logits[b.n_tokens] = logits;
        b.n_tokens++;
    }

    bool decode_batch(const std::vector<llama_token> &toks, int seq, int pos0,
                      const std::vector<bool> &logits_mask) {
        llama_batch b = api.batch_init(toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); i++)
            batch_add(b, toks[i], pos0+(int)i, seq, logits_mask[i]);
        int rc = api.decode(ctx, b);
        api.batch_free(b);
        return rc == 0;
    }

    llama_token top1_at(int idx) {
        const float *l = api.get_logits_ith(ctx, idx);
        if (!l) return -1;
        return (llama_token)std::distance(l, std::max_element(l, l + n_vocab));
    }

    llama_token sample_greedy() { return top1_at(-1); }

    bool decode_one(llama_token tok, int pos, int seq) {
        llama_batch b = api.batch_init(1, 0, 1);
        batch_add(b, tok, pos, seq, true);
        int rc = api.decode(ctx, b);
        api.batch_free(b);
        return rc == 0;
    }

    void clear() { api.memory_clear(api.get_memory(ctx), true); }

    ~Verifier() {
        if (ctx) api.ctx_free(ctx);
        if (model) api.model_free(model);
    }
};

// ═══════════════════════════════════════════════════════════════════════
// NPU Draft (FLM, linked directly)
// ═══════════════════════════════════════════════════════════════════════

struct Draft {
    xrt::device                npu;
    std::unique_ptr<AutoModel> engine;
    model_list                 models;

    void load(const std::string &list_path, const std::string &tag, int ctx_len) {
        std::string exe_dir = std::string(getenv("HOME") ? getenv("HOME") : "/root") + "/.config/flm";
        std::string lp = list_path;
        models = model_list(lp, exe_dir);
        npu = xrt::device(0);
        fprintf(stderr, "[NPU] Device opened\n");
        auto [resolved, info] = models.get_model_info(tag);
        engine = get_auto_model(tag, models, &npu).second;
        engine->load_model(models.get_model_path(resolved), info, ctx_len);
        fprintf(stderr, "[NPU] Model loaded\n");
    }

    std::string generate(const std::string &user_msg, int max_tokens, int &n_tok) {
        nlohmann::json msgs = nlohmann::json::array({
            {{"role", "system"}, {"content", "You are a helpful assistant. /no_think"}},
            {{"role", "user"}, {"content", user_msg}},
        });
        chat_meta_info_t meta;
        lm_uniform_input_t input;
        input.messages = msgs;
        engine->clear_context();
        if (!engine->insert(meta, input)) return "";
        engine->set_logprobs(5);
        std::stringstream ss;
        std::string text = engine->generate(meta, max_tokens, ss);
        n_tok = meta.generated_tokens;
        return text;
    }
};

// ═══════════════════════════════════════════════════════════════════════
// Boost: NPU draft → GPU verify → GPU takeover
// ═══════════════════════════════════════════════════════════════════════

static std::string build_chatml(const std::string &msg) {
    return "<|im_start|>system\nYou are a helpful assistant. /no_think<|im_end|>\n"
           "<|im_start|>user\n" + msg + "<|im_end|>\n"
           "<|im_start|>assistant\n<think>\n</think>\n";
}

struct Result {
    std::string text;
    int accepted = 0, total_draft = 0;
    double draft_ms = 0, verify_ms = 0, gen_ms = 0, total_ms = 0;
};

Result boost_run(Draft &D, Verifier &V, const std::string &user_msg,
                 int max_tokens, int draft_tokens, bool verbose) {
    Result R;
    auto t0 = Clock::now();

    // Step 1: NPU draft (direct C++ call)
    auto td = Clock::now();
    int n_gen = 0;
    std::string draft_text = D.generate(user_msg, draft_tokens, n_gen);
    R.draft_ms = ms_since(td);

    if (verbose)
        fprintf(stderr, "[BOOST] NPU: %d tokens in %.0fms: '%s'\n",
                n_gen, R.draft_ms, draft_text.substr(0, 80).c_str());

    if (draft_text.empty()) {
        R.total_ms = ms_since(t0);
        return R;
    }

    // Step 2: Tokenize with verifier tokenizer + verify
    auto tv = Clock::now();
    auto tok_base = V.tokenize(build_chatml(user_msg));
    auto tok_full = V.tokenize(build_chatml(user_msg) + draft_text);
    int n_base = (int)tok_base.size();
    int n_full = (int)tok_full.size();
    int n_draft = n_full - n_base;
    R.total_draft = n_draft;

    // Decode full prompt with logits at draft positions
    V.clear();
    std::vector<bool> mask(n_full, false);
    if (n_base > 0) mask[n_base - 1] = true;
    for (int i = n_base; i < n_full; i++) mask[i] = true;

    if (!V.decode_batch(tok_full, 0, 0, mask)) {
        R.text = "[decode failed]"; R.total_ms = ms_since(t0); return R;
    }

    // Rejection sampling — greedy top-1
    int accepted = 0;
    for (int i = 0; i < n_draft; i++) {
        int logit_idx = n_base - 1 + i;
        llama_token draft_tok = tok_full[n_base + i];
        llama_token top1 = V.top1_at(logit_idx);
        if (top1 == draft_tok) {
            accepted = i + 1;
        } else {
            if (verbose) {
                fprintf(stderr, "  reject[%d]: draft='%s' top1='%s'\n",
                        i, V.detokenize(draft_tok).c_str(), V.detokenize(top1).c_str());
            }
            break;
        }
    }
    R.accepted = accepted;
    R.verify_ms = ms_since(tv);

    std::string accepted_text;
    for (int i = n_base; i < n_base + accepted; i++)
        accepted_text += V.detokenize(tok_full[i]);

    if (verbose)
        fprintf(stderr, "[BOOST] Verified %d/%d in %.0fms: '%s'\n",
                accepted, n_draft, R.verify_ms, accepted_text.substr(0, 60).c_str());

    // Step 3: GPU takes over
    auto tg = Clock::now();
    int pos;
    if (accepted < n_draft) {
        V.clear();
        auto tok_acc = std::vector<llama_token>(tok_full.begin(), tok_full.begin() + n_base + accepted);
        std::vector<bool> m(tok_acc.size(), false); m.back() = true;
        V.decode_batch(tok_acc, 0, 0, m);
        pos = (int)tok_acc.size();
    } else {
        pos = n_full;
    }

    std::string cont;
    int remaining = max_tokens - accepted;
    for (int i = 0; i < remaining; i++) {
        llama_token tok = V.sample_greedy();
        if (tok < 0 || V.api.vocab_is_eog(V.vocab, tok)) break;
        std::string piece = V.detokenize(tok);
        if (piece.find("<|im_end|>") != std::string::npos) break;
        cont += piece;
        V.decode_one(tok, pos++, 0);
    }

    R.gen_ms = ms_since(tg);
    R.text = accepted_text + cont;
    R.total_ms = ms_since(t0);

    if (verbose)
        fprintf(stderr, "[BOOST] Total: %.0fms (d=%.0f v=%.0f g=%.0f)\n",
                R.total_ms, R.draft_ms, R.verify_ms, R.gen_ms);
    return R;
}

// GPU-only baseline
std::string gpu_only(Verifier &V, const std::string &msg, int max_tokens) {
    V.clear();
    auto toks = V.tokenize(build_chatml(msg));
    std::vector<bool> m(toks.size(), false); m.back() = true;
    V.decode_batch(toks, 0, 0, m);
    std::string out;
    int pos = (int)toks.size();
    for (int i = 0; i < max_tokens; i++) {
        llama_token t = V.sample_greedy();
        if (t < 0 || V.api.vocab_is_eog(V.vocab, t)) break;
        std::string p = V.detokenize(t);
        if (p.find("<|im_end|>") != std::string::npos) break;
        out += p;
        V.decode_one(t, pos++, 0);
    }
    return out;
}

// ═══════════════════════════════════════════════════════════════════════

int main(int argc, char **argv) {
    std::string verifier_path, llama_lib = "/opt/llama-cpp/lib/libllama.so";
    std::string model_list_path, draft_tag = "qwen3.5:0.8b";
    int n_ctx = 4096, n_gpu = 99, max_tokens = 80, draft_tokens = 64;
    bool verbose = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if      (a == "--verifier"     && i+1 < argc) verifier_path   = argv[++i];
        else if (a == "--llama-lib"    && i+1 < argc) llama_lib       = argv[++i];
        else if (a == "--model-list"   && i+1 < argc) model_list_path = argv[++i];
        else if (a == "--draft-tag"    && i+1 < argc) draft_tag       = argv[++i];
        else if (a == "--max-tokens"   && i+1 < argc) max_tokens      = std::stoi(argv[++i]);
        else if (a == "--draft-tokens" && i+1 < argc) draft_tokens    = std::stoi(argv[++i]);
        else if (a == "-v")                           verbose         = true;
    }

    if (verifier_path.empty() || model_list_path.empty()) {
        fprintf(stderr, "Usage: %s --verifier <gguf> --model-list <json> [-v]\n", argv[0]);
        return 1;
    }

    // Load NPU draft (FLM, linked)
    Draft D;
    D.load(model_list_path, draft_tag, 32768);

    // Load GPU verifier (llama.cpp, dlopen)
    fprintf(stderr, "\nLoading llama.cpp from %s\n", llama_lib.c_str());
    LlamaAPI api;
    if (!api.load(llama_lib.c_str())) return 1;

    Verifier V(api);
    V.load(verifier_path.c_str(), n_ctx, n_gpu);
    fprintf(stderr, "Verifier ready. vocab=%d\n\n", V.n_vocab);

    // Benchmark
    std::vector<std::string> prompts = {
        "What is the capital of France? Answer in one sentence.",
        "Explain quantum computing in 2 sentences.",
        "Name 3 primary colors.",
        "What is 15 * 23?",
        "Write a haiku about the ocean.",
        "Who wrote Romeo and Juliet?",
        "What is the speed of light in km/s?",
        "Explain photosynthesis in one sentence.",
    };

    printf("═══ GPU ONLY (native, no HTTP) ═══\n");
    double gpu_total = 0;
    for (auto &p : prompts) {
        auto t0 = Clock::now();
        std::string out = gpu_only(V, p, max_tokens);
        double ms = ms_since(t0);
        gpu_total += ms;
        printf("  %5.0fms | %s\n", ms, out.substr(0, 80).c_str());
    }
    printf("  AVG: %.0fms\n\n", gpu_total / prompts.size());

    printf("═══ BOOST (NPU direct + GPU direct, ZERO HTTP) ═══\n");
    double boost_total = 0;
    int acc_total = 0, draft_total = 0;
    for (auto &p : prompts) {
        Result r = boost_run(D, V, p, max_tokens, draft_tokens, verbose);
        boost_total += r.total_ms;
        acc_total += r.accepted;
        draft_total += r.total_draft;
        printf("  %5.0fms | %2d/%2d (%3.0f%%) | d=%4.0f v=%3.0f g=%4.0f | %s\n",
               r.total_ms, r.accepted, r.total_draft,
               r.total_draft > 0 ? 100.0 * r.accepted / r.total_draft : 0.0,
               r.draft_ms, r.verify_ms, r.gen_ms,
               r.text.substr(0, 70).c_str());
    }
    printf("  AVG: %.0fms, acceptance: %d/%d (%.0f%%)\n\n",
           boost_total / prompts.size(), acc_total, draft_total,
           draft_total > 0 ? 100.0 * acc_total / draft_total : 0.0);

    printf("═══ COMPARISON ═══\n");
    printf("  GPU avg:   %.0fms\n", gpu_total / prompts.size());
    printf("  Boost avg: %.0fms\n", boost_total / prompts.size());
    printf("  Ratio:     %.2fx\n", (boost_total / prompts.size()) / (gpu_total / prompts.size()));

    return 0;
}
