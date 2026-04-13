/**
 * boost_native.cpp — Native C++ speculative decoding: FLM (NPU) + llama.cpp (GPU)
 *
 * Eliminates Python/HTTP overhead for the verifier. Draft calls FLM via HTTP
 * (NPU compute >> HTTP overhead). Verifier uses llama.cpp C API directly.
 *
 * Build:
 *   g++ -std=c++17 -O2 -o boost_native boost_native.cpp \
 *       -I llama.cpp/include -I llama.cpp/common -I llama.cpp/vendor \
 *       -L llama.cpp/build/bin -lllama -lggml-base -lggml -lcurl \
 *       -Wl,-rpath,'$ORIGIN/llama.cpp/build/bin'
 *
 * Run:
 *   VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json \
 *   LD_LIBRARY_PATH=llama.cpp/build/bin:$LD_LIBRARY_PATH \
 *   ./boost_native --model <verifier.gguf> --flm-url http://host:8082 [--prompt "..."]
 */

#include "llama.h"
#include "common.h"
#include <nlohmann/json.hpp>

#include <curl/curl.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>

using json = nlohmann::json;
using Clock = std::chrono::high_resolution_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ═══════════════════════════════════════════════════════════════════════
// HTTP client (for FLM draft)
// ═══════════════════════════════════════════════════════════════════════

static size_t curl_write_cb(void *ptr, size_t size, size_t nmemb, std::string *data) {
    data->append((char *)ptr, size * nmemb);
    return size * nmemb;
}

static json http_post_json(const std::string &url, const json &body) {
    CURL *curl = curl_easy_init();
    if (!curl) throw std::runtime_error("curl_easy_init failed");

    std::string request_body = body.dump();
    std::string response_body;

    struct curl_slist *headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    // FLM keep-alive bug: force close
    headers = curl_slist_append(headers, "Connection: close");

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request_body.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_body);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L);

    CURLcode res = curl_easy_perform(curl);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK)
        throw std::runtime_error(std::string("curl error: ") + curl_easy_strerror(res));

    return json::parse(response_body);
}

// ═══════════════════════════════════════════════════════════════════════
// FLM Draft
// ═══════════════════════════════════════════════════════════════════════

struct DraftResult {
    std::string text;
    std::vector<std::string> tokens;
    std::vector<float>       logprobs;
};

static DraftResult flm_draft(const std::string &flm_url, const std::string &model,
                              const std::string &prompt, int max_tokens) {
    json req = {
        {"model", model},
        {"messages", json::array({
            {{"role", "system"}, {"content", "You are a helpful assistant. /no_think"}},
            {{"role", "user"}, {"content", prompt}},
        })},
        {"max_tokens", max_tokens},
        {"temperature", 0},
        {"logprobs", true},
        {"top_logprobs", 5},
        {"stream", false},
    };

    json resp = http_post_json(flm_url + "/v1/chat/completions", req);
    auto &choice = resp["choices"][0];

    DraftResult dr;
    dr.text = choice["message"]["content"].get<std::string>();

    if (choice.contains("logprobs") && !choice["logprobs"].is_null()) {
        for (auto &entry : choice["logprobs"]["content"]) {
            dr.tokens.push_back(entry["token"].get<std::string>());
            dr.logprobs.push_back(entry["logprob"].get<float>());
        }
    }
    return dr;
}

// ═══════════════════════════════════════════════════════════════════════
// Verifier (llama.cpp native)
// ═══════════════════════════════════════════════════════════════════════

struct Verifier {
    llama_model   *model  = nullptr;
    llama_context *ctx    = nullptr;
    const llama_vocab *vocab = nullptr;
    int n_vocab = 0;

    void load(const char *model_path, int n_ctx, int n_gpu_layers) {
        auto mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        model = llama_model_load_from_file(model_path, mparams);
        if (!model) throw std::runtime_error("Failed to load model");

        auto cparams = llama_context_default_params();
        cparams.n_ctx   = n_ctx;
        cparams.n_batch = n_ctx;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        ctx = llama_init_from_model(model, cparams);
        if (!ctx) throw std::runtime_error("Failed to create context");

        vocab   = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);
    }

    std::vector<llama_token> tokenize(const std::string &text, bool add_bos = false) {
        int n_max = text.size() + 64;
        std::vector<llama_token> tokens(n_max);
        int n = llama_tokenize(vocab, text.c_str(), text.size(),
                               tokens.data(), n_max, add_bos, true);
        if (n < 0) {
            tokens.resize(-n);
            n = llama_tokenize(vocab, text.c_str(), text.size(),
                               tokens.data(), -n, add_bos, true);
        }
        tokens.resize(n);
        return tokens;
    }

    std::string detokenize(llama_token tok) {
        char buf[256];
        int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n < 0) return "";
        return std::string(buf, n);
    }

    // Decode a batch of tokens, requesting logits at specified positions.
    // Returns true on success.
    bool decode_batch(const std::vector<llama_token> &tokens,
                      int seq_id, int pos_start,
                      const std::vector<bool> &need_logits) {
        llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
        for (size_t i = 0; i < tokens.size(); i++) {
            common_batch_add(batch, tokens[i], pos_start + (int)i,
                            {seq_id}, need_logits[i]);
        }
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        return rc == 0;
    }

    // Get log-probability of a specific token at a batch position
    float logprob_at(int batch_idx, llama_token tok) {
        const float *logits = llama_get_logits_ith(ctx, batch_idx);
        if (!logits) return -INFINITY;

        // log-softmax
        float max_l = logits[0];
        for (int i = 1; i < n_vocab; i++)
            max_l = std::max(max_l, logits[i]);
        double sum = 0.0;
        for (int i = 0; i < n_vocab; i++)
            sum += std::exp(double(logits[i] - max_l));
        float log_sum = max_l + (float)std::log(sum);
        return logits[tok] - log_sum;
    }

    // Get the top-1 token at a batch position
    llama_token top1_at(int batch_idx) {
        const float *logits = llama_get_logits_ith(ctx, batch_idx);
        if (!logits) return -1;
        return (llama_token)std::distance(logits,
            std::max_element(logits, logits + n_vocab));
    }

    // Greedy-generate one token from the last position
    llama_token sample_greedy() {
        const float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits) return -1;
        return (llama_token)std::distance(logits,
            std::max_element(logits, logits + n_vocab));
    }

    void clear() {
        llama_memory_clear(llama_get_memory(ctx), true);
    }

    ~Verifier() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};

// ═══════════════════════════════════════════════════════════════════════
// Boost: NPU draft + GPU verify & generate
// ═══════════════════════════════════════════════════════════════════════

struct BoostResult {
    std::string text;
    int accepted    = 0;
    int total_draft = 0;
    double draft_ms = 0;
    double verify_ms = 0;
    double gen_ms   = 0;
    double total_ms = 0;
};

static std::string build_chatml(const std::string &user_msg) {
    return "<|im_start|>system\nYou are a helpful assistant. /no_think<|im_end|>\n"
           "<|im_start|>user\n" + user_msg + "<|im_end|>\n"
           "<|im_start|>assistant\n<think>\n</think>\n";
}

BoostResult boost(Verifier &V, const std::string &flm_url, const std::string &flm_model,
                  const std::string &user_msg, int max_tokens, int draft_tokens, bool verbose) {
    BoostResult result;
    auto t0 = Clock::now();

    // Build prompts
    std::string prompt_base = build_chatml(user_msg);

    // Step 1: NPU draft (HTTP call — NPU compute dominates)
    auto t_draft = Clock::now();
    DraftResult draft = flm_draft(flm_url, flm_model, user_msg, draft_tokens);
    result.draft_ms = ms_since(t_draft);

    if (draft.tokens.empty()) {
        // Fallback: no draft, just GPU
        // (simplified — would need full GPU generate)
        result.total_ms = ms_since(t0);
        result.text = "[no draft]";
        return result;
    }

    if (verbose)
        fprintf(stderr, "[BOOST] NPU: %zu tokens in %.0fms: '%s'\n",
                draft.tokens.size(), result.draft_ms, draft.text.c_str());

    // Step 2: Tokenize prompt + draft with verifier's tokenizer
    auto t_verify = Clock::now();
    std::string prompt_full = prompt_base + draft.text;
    auto tok_base = V.tokenize(prompt_base);
    auto tok_full = V.tokenize(prompt_full);
    int n_base  = (int)tok_base.size();
    int n_full  = (int)tok_full.size();
    int n_draft = n_full - n_base;

    result.total_draft = n_draft;

    // Step 3: Decode full prompt (base + draft) with logits at draft positions
    V.clear();
    std::vector<bool> need_logits(n_full, false);
    // Need logits at base positions that predict draft tokens (base[-1] predicts draft[0])
    if (n_base > 0) need_logits[n_base - 1] = true;
    for (int i = n_base; i < n_full; i++)
        need_logits[i] = true;

    if (!V.decode_batch(tok_full, 0, 0, need_logits)) {
        result.text = "[decode failed]";
        result.total_ms = ms_since(t0);
        return result;
    }

    // Step 4: Rejection sampling on draft tokens
    int accepted = 0;
    for (int i = 0; i < n_draft; i++) {
        int logit_idx = n_base - 1 + i;  // logits at prev position predict this token
        llama_token draft_tok = tok_full[n_base + i];
        llama_token top1 = V.top1_at(logit_idx);

        if (top1 == draft_tok) {
            accepted = i + 1;
        } else {
            if (verbose) {
                std::string draft_s = V.detokenize(draft_tok);
                std::string top1_s  = V.detokenize(top1);
                float lp = V.logprob_at(logit_idx, draft_tok);
                fprintf(stderr, "  reject[%d]: draft='%s' verifier_top1='%s' lp=%.3f\n",
                        i, draft_s.c_str(), top1_s.c_str(), lp);
            }
            break;
        }
    }
    if (accepted == n_draft && n_draft > 0) {
        // Check: the last draft token's logits are at position n_full-1
        // which is already decoded. No extra work needed.
    }

    result.accepted = accepted;
    result.verify_ms = ms_since(t_verify);

    // Build accepted text
    std::string accepted_text;
    for (int i = n_base; i < n_base + accepted; i++)
        accepted_text += V.detokenize(tok_full[i]);

    if (verbose)
        fprintf(stderr, "[BOOST] Accepted %d/%d: '%s' (verify %.0fms)\n",
                accepted, n_draft, accepted_text.c_str(), result.verify_ms);

    // Step 5: GPU takes over — generate remaining tokens
    auto t_gen = Clock::now();
    int pos = n_base + accepted;  // KV cache is filled up to n_full, but we want from pos

    // If partial acceptance, we need to re-decode from the accepted prefix
    // because KV cache has the wrong tokens after the acceptance point
    if (accepted < n_draft) {
        V.clear();
        auto tok_accepted = std::vector<llama_token>(tok_full.begin(), tok_full.begin() + n_base + accepted);
        std::vector<bool> nl(tok_accepted.size(), false);
        nl.back() = true;  // only need logits at last position
        V.decode_batch(tok_accepted, 0, 0, nl);
        pos = (int)tok_accepted.size();
    }

    // Greedy autoregressive generation
    std::string continuation;
    int remaining = max_tokens - accepted;
    for (int i = 0; i < remaining; i++) {
        llama_token tok = V.sample_greedy();
        if (tok < 0 || llama_vocab_is_eog(V.vocab, tok))
            break;

        std::string piece = V.detokenize(tok);
        // Stop at ChatML markers
        if (piece.find("<|im_end|>") != std::string::npos ||
            piece.find("<|endoftext|>") != std::string::npos)
            break;

        continuation += piece;

        // Feed token back for next iteration
        llama_batch batch = llama_batch_init(1, 0, 1);
        common_batch_add(batch, tok, pos++, {0}, true);
        llama_decode(V.ctx, batch);
        llama_batch_free(batch);
    }

    result.gen_ms = ms_since(t_gen);
    result.text = accepted_text + continuation;
    result.total_ms = ms_since(t0);

    if (verbose)
        fprintf(stderr, "[BOOST] Gen: %.0fms | Total: %.0fms (draft=%.0f verify=%.0f gen=%.0f)\n",
                result.gen_ms, result.total_ms, result.draft_ms, result.verify_ms, result.gen_ms);

    return result;
}

// ═══════════════════════════════════════════════════════════════════════
// GPU-only baseline
// ═══════════════════════════════════════════════════════════════════════

static std::string gpu_only(Verifier &V, const std::string &user_msg, int max_tokens) {
    std::string prompt = build_chatml(user_msg);
    auto tokens = V.tokenize(prompt);

    V.clear();
    std::vector<bool> nl(tokens.size(), false);
    nl.back() = true;
    V.decode_batch(tokens, 0, 0, nl);

    std::string output;
    int pos = (int)tokens.size();
    for (int i = 0; i < max_tokens; i++) {
        llama_token tok = V.sample_greedy();
        if (tok < 0 || llama_vocab_is_eog(V.vocab, tok)) break;
        std::string piece = V.detokenize(tok);
        if (piece.find("<|im_end|>") != std::string::npos) break;
        output += piece;

        llama_batch batch = llama_batch_init(1, 0, 1);
        common_batch_add(batch, tok, pos++, {0}, true);
        llama_decode(V.ctx, batch);
        llama_batch_free(batch);
    }
    return output;
}

// ═══════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════

int main(int argc, char **argv) {
    // Parse args
    std::string model_path, flm_url = "http://172.20.0.2:8082", flm_model = "qwen3.5:0.8b";
    int n_ctx = 4096, n_gpu = 99, max_tokens = 80, draft_tokens = 64;
    bool verbose = false;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc)       model_path   = argv[++i];
        else if (arg == "--flm-url" && i + 1 < argc) flm_url     = argv[++i];
        else if (arg == "--flm-model" && i + 1 < argc) flm_model = argv[++i];
        else if (arg == "--ctx" && i + 1 < argc)     n_ctx        = std::stoi(argv[++i]);
        else if (arg == "--gpu-layers" && i + 1 < argc) n_gpu    = std::stoi(argv[++i]);
        else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (arg == "--draft-tokens" && i + 1 < argc) draft_tokens = std::stoi(argv[++i]);
        else if (arg == "-v" || arg == "--verbose")  verbose      = true;
    }

    if (model_path.empty()) {
        fprintf(stderr, "Usage: %s --model <verifier.gguf> [--flm-url URL] [-v]\n", argv[0]);
        return 1;
    }

    // Init
    curl_global_init(CURL_GLOBAL_DEFAULT);

    Verifier V;
    fprintf(stderr, "Loading verifier: %s\n", model_path.c_str());
    V.load(model_path.c_str(), n_ctx, n_gpu);
    fprintf(stderr, "Ready. vocab=%d\n\n", V.n_vocab);

    // Benchmark prompts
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
    printf("═══ GPU ONLY ═══\n");
    double gpu_total = 0;
    for (auto &p : prompts) {
        auto t0 = Clock::now();
        std::string out = gpu_only(V, p, max_tokens);
        double ms = ms_since(t0);
        gpu_total += ms;
        printf("  %5.0fms | %s\n", ms, out.substr(0, 80).c_str());
    }
    printf("  AVG: %.0fms\n\n", gpu_total / prompts.size());

    // Boost mode
    printf("═══ BOOST (0.8B NPU → %s GPU) ═══\n", model_path.c_str());
    double boost_total = 0;
    int total_accepted = 0, total_draft_all = 0;
    for (auto &p : prompts) {
        auto r = boost(V, flm_url, flm_model, p, max_tokens, draft_tokens, verbose);
        boost_total += r.total_ms;
        total_accepted += r.accepted;
        total_draft_all += r.total_draft;
        printf("  %5.0fms | %d/%d (%3.0f%%) | d=%.0f v=%.0f g=%.0f | %s\n",
               r.total_ms, r.accepted, r.total_draft,
               r.total_draft > 0 ? 100.0 * r.accepted / r.total_draft : 0.0,
               r.draft_ms, r.verify_ms, r.gen_ms,
               r.text.substr(0, 70).c_str());
    }
    printf("  AVG: %.0fms, acceptance: %d/%d (%.0f%%)\n\n",
           boost_total / prompts.size(),
           total_accepted, total_draft_all,
           total_draft_all > 0 ? 100.0 * total_accepted / total_draft_all : 0.0);

    printf("═══ SPEEDUP ═══\n");
    printf("  GPU avg:   %.0fms\n", gpu_total / prompts.size());
    printf("  Boost avg: %.0fms\n", boost_total / prompts.size());
    printf("  Ratio:     %.2fx\n", (boost_total / prompts.size()) / (gpu_total / prompts.size()));

    curl_global_cleanup();
    return 0;
}
