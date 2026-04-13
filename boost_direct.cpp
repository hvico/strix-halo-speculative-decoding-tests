/**
 * boost_direct.cpp — Zero-overhead speculative decoding: NPU + GPU, no HTTP
 *
 * Links FLM (AutoModel) and llama.cpp (libllama) directly.
 * Both NPU draft and GPU verify/generate are native C++ calls.
 *
 * Must be compiled inside the FLM container where NPU libs are available,
 * with llama.cpp headers+libs mounted.
 */

#include "llama.h"
#include <vector>

// Inline common_batch_add to avoid linking libcommon.a (conflicts with FLM)
static void common_batch_add(llama_batch &batch, llama_token id, llama_pos pos,
                              const std::vector<llama_seq_id> &seq_ids, bool logits) {
    batch.token   [batch.n_tokens] = id;
    batch.pos     [batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = (int32_t)seq_ids.size();
    for (size_t i = 0; i < seq_ids.size(); i++)
        batch.seq_id[batch.n_tokens][i] = seq_ids[i];
    batch.logits  [batch.n_tokens] = logits;
    batch.n_tokens++;
}

// FLM headers
#include "AutoModel/all_models.hpp"
#include "model_list.hpp"

#include <cmath>
#include <cstdio>
#include <chrono>
#include <string>
#include <vector>
#include <sstream>
#include <algorithm>

using Clock = std::chrono::high_resolution_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ═══════════════════════════════════════════════════════════════════════
// GPU Verifier (llama.cpp C API)
// ═══════════════════════════════════════════════════════════════════════

struct Verifier {
    llama_model   *model  = nullptr;
    llama_context *ctx    = nullptr;
    const llama_vocab *vocab = nullptr;
    int n_vocab = 0;

    void load(const char *path, int n_ctx, int n_gpu) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = n_gpu;
        model = llama_model_load_from_file(path, mp);
        if (!model) throw std::runtime_error("Failed to load verifier");
        auto cp = llama_context_default_params();
        cp.n_ctx = n_ctx; cp.n_batch = n_ctx;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("Failed to create context");
        vocab = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);
    }

    std::vector<llama_token> tokenize(const std::string &text) {
        int n_max = text.size() + 64;
        std::vector<llama_token> toks(n_max);
        int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), n_max, false, true);
        if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), -n, false, true); }
        toks.resize(n);
        return toks;
    }

    std::string detokenize(llama_token t) {
        char buf[256];
        int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        return n > 0 ? std::string(buf, n) : "";
    }

    bool decode(const std::vector<llama_token> &toks, int seq, int pos0, const std::vector<bool> &logits_mask) {
        llama_batch b = llama_batch_init(toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); i++)
            common_batch_add(b, toks[i], pos0+(int)i, {seq}, logits_mask[i]);
        int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        return rc == 0;
    }

    llama_token top1_at(int idx) {
        const float *l = llama_get_logits_ith(ctx, idx);
        return l ? (llama_token)std::distance(l, std::max_element(l, l + n_vocab)) : -1;
    }

    llama_token sample_greedy() { return top1_at(-1); }

    // Decode a single token and get logits
    bool decode_one(llama_token tok, int pos, int seq) {
        llama_batch b = llama_batch_init(1, 0, 1);
        common_batch_add(b, tok, pos, {seq}, true);
        int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        return rc == 0;
    }

    void clear() { llama_memory_clear(llama_get_memory(ctx), true); }
    ~Verifier() { if (ctx) llama_free(ctx); if (model) llama_model_free(model); }
};

// ═══════════════════════════════════════════════════════════════════════
// NPU Draft (FLM AutoModel, direct)
// ═══════════════════════════════════════════════════════════════════════

struct Draft {
    xrt::device                npu_device;
    std::unique_ptr<AutoModel> engine;
    model_list                 models;
    bool ready = false;

    void load(const std::string &model_list_path, const std::string &model_tag, int ctx_len) {
        // Init NPU
        npu_device = xrt::device(0);
        fprintf(stderr, "[NPU] Device opened\n");

        // Load model list.
        // exe_dir is used to resolve relative "model_path" and xclbin paths.
        // FLM stores downloaded models in ~/.config/flm/models/ and xclbins
        // are symlinked from /opt/fastflowlm/bin/xclbins/.
        // We use ~/.config/flm as exe_dir so "models/Qwen3.5-0.8B-NPU2" resolves.
        std::string exe_dir = std::string(getenv("HOME") ? getenv("HOME") : "/root") + "/.config/flm";
        std::string list_path = model_list_path;
        models = model_list(list_path, exe_dir);

        // Create engine for model family
        auto [resolved_tag, model_info] = models.get_model_info(model_tag);
        engine = get_auto_model(model_tag, models, &npu_device).second;

        // Load weights onto NPU
        std::string model_path = models.get_model_path(resolved_tag);
        fprintf(stderr, "[NPU] Loading: %s\n", model_path.c_str());
        engine->load_model(model_path, model_info, ctx_len);
        engine->configure_parameter("system_prompt", std::string(""));
        ready = true;
        fprintf(stderr, "[NPU] Ready\n");
    }

    // Generate draft text. Returns the generated text.
    std::string generate(const std::string &user_msg, int max_tokens, int &n_tokens_out, double &ms_out) {
        auto t0 = Clock::now();

        // Build messages with /no_think
        nlohmann::json messages = nlohmann::json::array({
            {{"role", "system"}, {"content", "You are a helpful assistant. /no_think"}},
            {{"role", "user"}, {"content", user_msg}},
        });

        chat_meta_info_t meta;
        lm_uniform_input_t input;
        input.messages = messages;

        engine->clear_context();
        if (!engine->insert(meta, input)) {
            ms_out = ms_since(t0);
            return "[prefill failed]";
        }

        // Enable logprobs collection
        engine->set_logprobs(5);

        std::stringstream ss;
        std::string text = engine->generate(meta, max_tokens, ss);
        n_tokens_out = meta.generated_tokens;
        ms_out = ms_since(t0);
        return text;
    }
};

// ═══════════════════════════════════════════════════════════════════════
// Chunked Boost: NPU draft → GPU verify chunk → GPU takeover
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

    // Step 1: NPU generates draft (direct C++ call — no HTTP)
    int n_gen = 0;
    double draft_ms = 0;
    std::string draft_text = D.generate(user_msg, draft_tokens, n_gen, draft_ms);
    R.draft_ms = draft_ms;

    if (verbose)
        fprintf(stderr, "[BOOST] NPU draft: %d tokens in %.0fms: '%s'\n",
                n_gen, draft_ms, draft_text.substr(0, 80).c_str());

    if (draft_text.empty() || n_gen == 0) {
        R.total_ms = ms_since(t0);
        R.text = "[empty draft]";
        return R;
    }

    // Step 2: Tokenize with verifier's tokenizer
    auto t_v = Clock::now();
    std::string prompt_base = build_chatml(user_msg);
    std::string prompt_full = prompt_base + draft_text;
    auto tok_base = V.tokenize(prompt_base);
    auto tok_full = V.tokenize(prompt_full);
    int n_base  = (int)tok_base.size();
    int n_full  = (int)tok_full.size();
    int n_draft = n_full - n_base;
    R.total_draft = n_draft;

    // Step 3: GPU decodes full prompt with logits at draft positions
    V.clear();
    std::vector<bool> logits_mask(n_full, false);
    if (n_base > 0) logits_mask[n_base - 1] = true;  // predicts first draft token
    for (int i = n_base; i < n_full; i++) logits_mask[i] = true;

    if (!V.decode(tok_full, 0, 0, logits_mask)) {
        R.text = "[decode failed]";
        R.total_ms = ms_since(t0);
        return R;
    }

    // Step 4: Rejection sampling — greedy top-1 match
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
    R.verify_ms = ms_since(t_v);

    // Build accepted text
    std::string accepted_text;
    for (int i = n_base; i < n_base + accepted; i++)
        accepted_text += V.detokenize(tok_full[i]);

    if (verbose)
        fprintf(stderr, "[BOOST] Verified %d/%d in %.0fms: '%s'\n",
                accepted, n_draft, R.verify_ms, accepted_text.substr(0, 60).c_str());

    // Step 5: GPU takes over — generate the rest
    auto t_g = Clock::now();
    int pos;

    if (accepted < n_draft) {
        // Partial: re-decode accepted prefix (KV cache has wrong tokens after rejection)
        V.clear();
        auto tok_acc = std::vector<llama_token>(tok_full.begin(), tok_full.begin() + n_base + accepted);
        std::vector<bool> mask(tok_acc.size(), false);
        mask.back() = true;
        V.decode(tok_acc, 0, 0, mask);
        pos = (int)tok_acc.size();
    } else {
        // Full accept: KV cache is correct, last logits at n_full-1
        pos = n_full;
    }

    // Autoregressive generation — GPU runs until done
    std::string continuation;
    int remaining = max_tokens - accepted;
    for (int i = 0; i < remaining; i++) {
        llama_token tok = V.sample_greedy();
        if (tok < 0 || llama_vocab_is_eog(V.vocab, tok)) break;

        std::string piece = V.detokenize(tok);
        if (piece.find("<|im_end|>") != std::string::npos) break;
        continuation += piece;

        V.decode_one(tok, pos++, 0);
    }

    R.gen_ms = ms_since(t_g);
    R.text = accepted_text + continuation;
    R.total_ms = ms_since(t0);

    if (verbose)
        fprintf(stderr, "[BOOST] GPU gen: %.0fms | Total: %.0fms (d=%.0f v=%.0f g=%.0f)\n",
                R.gen_ms, R.total_ms, R.draft_ms, R.verify_ms, R.gen_ms);
    return R;
}

// GPU-only baseline
std::string gpu_only(Verifier &V, const std::string &msg, int max_tokens) {
    V.clear();
    auto toks = V.tokenize(build_chatml(msg));
    std::vector<bool> mask(toks.size(), false);
    mask.back() = true;
    V.decode(toks, 0, 0, mask);

    std::string out;
    int pos = (int)toks.size();
    for (int i = 0; i < max_tokens; i++) {
        llama_token t = V.sample_greedy();
        if (t < 0 || llama_vocab_is_eog(V.vocab, t)) break;
        std::string p = V.detokenize(t);
        if (p.find("<|im_end|>") != std::string::npos) break;
        out += p;
        V.decode_one(t, pos++, 0);
    }
    return out;
}

// ═══════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════

int main(int argc, char **argv) {
    std::string verifier_path, model_list_path, draft_tag = "qwen3.5:0.8b";
    int n_ctx = 4096, n_gpu = 99, max_tokens = 80, draft_tokens = 64, draft_ctx = 32768;
    bool verbose = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if      (a == "--verifier"    && i+1 < argc) verifier_path   = argv[++i];
        else if (a == "--model-list"  && i+1 < argc) model_list_path = argv[++i];
        else if (a == "--draft-tag"   && i+1 < argc) draft_tag       = argv[++i];
        else if (a == "--draft-ctx"   && i+1 < argc) draft_ctx       = std::stoi(argv[++i]);
        else if (a == "--ctx"         && i+1 < argc) n_ctx           = std::stoi(argv[++i]);
        else if (a == "--gpu-layers"  && i+1 < argc) n_gpu           = std::stoi(argv[++i]);
        else if (a == "--max-tokens"  && i+1 < argc) max_tokens      = std::stoi(argv[++i]);
        else if (a == "--draft-tokens"&& i+1 < argc) draft_tokens    = std::stoi(argv[++i]);
        else if (a == "-v")                          verbose         = true;
    }

    if (verifier_path.empty() || model_list_path.empty()) {
        fprintf(stderr,
            "Usage: %s --verifier <gguf> --model-list <model_list.json> [options]\n"
            "  --draft-tag TAG     FLM model tag (default: qwen3.5:0.8b)\n"
            "  --draft-ctx N       Draft context length (default: 32768)\n"
            "  --ctx N             Verifier context (default: 4096)\n"
            "  --gpu-layers N      GPU layers (default: 99)\n"
            "  --max-tokens N      Max output tokens (default: 80)\n"
            "  --draft-tokens N    Draft burst size (default: 64)\n"
            "  -v                  Verbose\n", argv[0]);
        return 1;
    }

    // Load NPU draft model
    Draft D;
    D.load(model_list_path, draft_tag, draft_ctx);

    // Load GPU verifier model
    fprintf(stderr, "\nLoading verifier (GPU): %s\n", verifier_path.c_str());
    Verifier V;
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

    // GPU-only baseline
    printf("═══ GPU ONLY (native) ═══\n");
    double gpu_total = 0;
    for (auto &p : prompts) {
        auto t0 = Clock::now();
        std::string out = gpu_only(V, p, max_tokens);
        double ms = ms_since(t0);
        gpu_total += ms;
        printf("  %5.0fms | %s\n", ms, out.substr(0, 80).c_str());
    }
    printf("  AVG: %.0fms\n\n", gpu_total / prompts.size());

    // Boost: NPU draft + GPU verify + GPU generate
    printf("═══ BOOST (NPU direct + GPU native) ═══\n");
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
    printf("  GPU:   %.0fms\n", gpu_total / prompts.size());
    printf("  Boost: %.0fms\n", boost_total / prompts.size());
    printf("  Ratio: %.2fx\n", (boost_total / prompts.size()) / (gpu_total / prompts.size()));

    return 0;
}
