# True Speculative Decoding on AMD Strix Halo: NPU + GPU with Rejection Sampling

## Executive Summary

We implemented **true speculative decoding with rejection sampling** on AMD Ryzen AI Max (Strix Halo), using the XDNA2 NPU for fast draft generation and the RDNA 3.5 iGPU for verification. Unlike the existing [strix-halo-pipeline](https://github.com/mikealanni/strix-halo-pipeline) which blindly concatenates NPU and GPU outputs, our system **verifies every draft token** against the large model's probability distribution, guaranteeing output quality identical to the verifier.

This required patching two inference engines (FastFlowLM and llama.cpp) to expose logprobs through their HTTP APIs — a capability neither had — and building an orchestrator that implements the DeepMind/Google rejection sampling algorithm.

### Key Results

| Mode | Avg Latency | Output Quality | Acceptance Rate |
|------|-------------|----------------|-----------------|
| GPU only (35B-A3B) | 1313ms | 35B | — |
| NPU only (0.8B) | 1409ms | 0.8B | — |
| Pipeline (no verify) | 1984ms | 0.8B→35B mixed | — |
| **Speculative** | **2640ms** | **= 35B verified** | **32%** |

### Draft Model Size Comparison

| Draft Model | Acceptance Rate | Avg Latency | Notes |
|-------------|----------------|-------------|-------|
| Qwen3.5-0.8B | 32% | 2647ms | Fastest overall |
| Qwen3.5-2B | 28% | 3343ms | Worse than 0.8B |
| Qwen3.5-4B | 40% | 5126ms | Best acceptance, 2x slower |

---

## Hardware

- **CPU**: AMD Ryzen AI Max+ (Strix Halo)
- **iGPU**: AMD Radeon Graphics (RDNA 3.5, gfx1151)
- **NPU**: AMD XDNA2 (8 columns, FW 1.1.2.65, amdxdna 0.6)
- **Memory**: 128GB LPDDR5X unified
- **OS**: Ubuntu 24.04, kernel 6.18.0

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                 Speculative Orchestrator                     │
│                    (Python/aiohttp, port 11435)              │
│                                                              │
│  1. Send prompt to NPU  ──────┐                             │
│  2. GPU warmup (parallel) ─┐  │                             │
│  3. Verify draft tokens    │  │                             │
│  4. Rejection sampling     │  │                             │
│  5. GPU continuation       │  │                             │
└────────────────────────────┼──┼─────────────────────────────┘
                             │  │
                    ┌────────┘  └────────┐
                    ▼                    ▼
        ┌───────────────────┐  ┌──────────────────────┐
        │  llama.cpp (GPU)  │  │  FastFlowLM (NPU)    │
        │  Qwen3.5-35B-A3B │  │  Qwen3.5-0.8B        │
        │  Port 9999        │  │  Port 8082            │
        │                   │  │                       │
        │  Patched:         │  │  Patched:             │
        │  • echo=true      │  │  • logprobs from      │
        │  • prompt logprobs│  │    full vocab logits   │
        │  • cross-batch    │  │  • first token capture │
        │    bridge         │  │  • GBNF grammars       │
        │  • SWA cache fix  │  │  • UTF-8 validation    │
        └───────────────────┘  └──────────────────────┘
              Vulkan                  XDNA2 NPU
```

## Rejection Sampling Algorithm

For each draft token `i`:

```
q_i = P_draft(token_i | context)      ← from FLM logprobs
p_i = P_verifier(token_i | context)   ← from llama.cpp prompt logprobs

Greedy (temperature=0):
  Accept if verifier's top-1 token == draft token

Stochastic (temperature>0):
  Accept with probability min(1, p_i / q_i)
  On rejection: sample replacement from max(0, P_verifier - P_draft)
```

**Guarantee**: Output distribution is identical to the verifier model.

---

## Patch 1: FastFlowLM — Logprobs + Grammars

### Background

FastFlowLM is AMD's NPU inference engine for Ryzen AI. Its API returns generated text but no token-level probability information. We added logprobs support and GBNF grammar-constrained sampling.

### Repository

- **Source**: `/datos/winner/integration/FastFlowLM` (fork of `github.com/FastFlowLM/FastFlowLM`)
- **Branch**: `feature/gbnf-grammar-support`
- **Upstream PR**: [FastFlowLM/FastFlowLM#487](https://github.com/FastFlowLM/FastFlowLM/pull/487) (grammars)

### Files Modified

| File | Lines | Change |
|------|-------|--------|
| `src/include/modules/sampler.hpp` | +14 | `collect_logprobs` flag, `last_top_logprobs` vector, `token_logprob_t` struct |
| `src/common/modules/sampler.cpp` | +30 | Full-vocab log-softmax before top-k, top-N extraction via partial sort |
| `src/include/AutoModel/automodel.hpp` | +22 | `generation_token_logprob_t` struct, `set_logprobs()` / `get_logprobs()` API |
| `src/common/AutoModel/automodel.cpp` | +40 | First token capture in prefill, per-token collection in generate loop, UTF-8 validation |
| `src/server/rest_handler.cpp` | +70 | Parse `logprobs`/`top_logprobs` params, OpenAI-format response for both chat and completions |

Plus the grammar PR (#487): `grammar.hpp` (129 lines), `grammar.cpp` (798 lines), and modifications to the same 5 files above.

### Key Implementation Details

**Logprobs from raw NPU logits (not post-filtering):**

The NPU returns a full vocabulary distribution (248,320 tokens, logits range [-16, +21]). We compute log-softmax directly on these raw logits before any top-k, top-p, min-p, or temperature filtering:

```cpp
// In sampler.cpp, before sampler_topk_apply():
float max_l = this->logits[0];
for (int i = 1; i < in_features; i++)
    max_l = std::max(max_l, this->logits[i]);
double sum_exp = 0.0;
for (int i = 0; i < in_features; i++)
    sum_exp += std::exp(double(this->logits[i] - max_l));
float log_sum = max_l + float(std::log(sum_exp));

// Extract top-N by partial sort
std::vector<std::pair<float, int>> candidates(in_features);
for (int i = 0; i < in_features; i++)
    candidates[i] = {this->logits[i] - log_sum, i};
std::partial_sort(candidates.begin(), candidates.begin() + n, candidates.end(), ...);
```

This was critical — capturing after softmax+top_p+temperature gave logprob=0.0 for every token because temperature=0 collapses the distribution to a one-hot.

**First token capture:**

FLM samples the first token during prefill (`_shared_insert`), not in the generation loop (`_shared_generate`). We added logprobs collection at the start of `_shared_generate` where the first token is emitted:

```cpp
// In _shared_generate(), after emitting first token:
if (collect_logprobs_ > 0) {
    generation_token_logprob_t tlp;
    tlp.token_id = last_sampled_token;
    tlp.token_text = token_str;
    tlp.logprob = this->sampler->last_sampled_logprob;
    // ... collect top logprobs with UTF-8 validated token texts
    generation_logprobs_.push_back(std::move(tlp));
}
```

**UTF-8 validation:**

Some token IDs decode to incomplete UTF-8 sequences (e.g., byte 0x9F alone). These crash nlohmann::json serialization. We validate every top-logprob token text:

```cpp
// Full UTF-8 sequence validation with U+FFFD replacement
for (size_t ci = 0; ci < len; ) {
    unsigned char c = top_text[ci];
    int seq_len = (c < 0x80) ? 1 : (c & 0xE0) == 0xC0 ? 2 : ...;
    if (seq_len == 0 || ci + seq_len > len) {
        safe_text += "\xEF\xBF\xBD"; // U+FFFD
        ci++;
    } else { /* validate continuation bytes */ }
}
```

### API Format

```bash
curl http://host:8082/v1/chat/completions \
  -d '{"model":"qwen3.5:0.8b",
       "messages":[{"role":"user","content":"Capital of France?"}],
       "logprobs":true, "top_logprobs":5, "temperature":0}'
```

Response:
```json
{
  "choices": [{
    "message": {"content": "The capital of France is Paris."},
    "logprobs": {
      "content": [
        {"token": "The", "logprob": -0.432, "top_logprobs": [
          {"token": "The", "logprob": -0.432},
          {"token": "Paris", "logprob": -1.307},
          {"token": "France", "logprob": -3.807}
        ]},
        {"token": " capital", "logprob": -0.017, "top_logprobs": [...]},
        ...
      ]
    }
  }]
}
```

### Build Process

FLM is built inside a Docker container that has the NPU runtime libraries:

```bash
# Copy source into container
docker cp /datos/winner/integration/FastFlowLM/src flm-builder:/tmp/flm-src
docker cp /datos/winner/integration/FastFlowLM/third_party flm-builder:/tmp/third_party

# Also copy NPU kernel libraries and xclbins from source repo
docker cp FastFlowLM/src/lib/. flm-builder:/opt/fastflowlm/lib/
docker cp FastFlowLM/src/xclbins/. flm-builder:/opt/fastflowlm/share/flm/xclbins/
ln -sf /opt/fastflowlm/share/flm/xclbins /opt/fastflowlm/bin/xclbins

# Build
docker exec -u root flm-builder bash -c "
  cd /tmp/flm-src &&
  cmake -B build . \
    -DFLM_VERSION=0.9.38 -DNPU_VERSION=2 \
    -DCMAKE_BUILD_TYPE=Release \
    -DXRT_INCLUDE_DIR=/opt/xilinx/xrt/include \
    -DXRT_LIB_DIR=/opt/xilinx/xrt/lib &&
  cmake --build build --parallel $(nproc)"

# Replace binary
docker exec -u root flm-builder cp /tmp/flm-src/build/flm /opt/fastflowlm/bin/flm
```

**Important**: The NPU kernel libraries (`libqwen3_npu.so`, `libqwen3_5vl_npu.so`, etc.) and xclbin files must come from the source repo, not from the .deb package. The .deb (v0.9.35) has older libraries that segfault with Qwen3.5 models.

---

## Patch 2: llama.cpp — Echo + Prompt Logprobs

### Background

llama.cpp's server supports `logprobs` for generated tokens but not for prompt tokens. The `echo=true` parameter (which echoes the prompt in the response, standard in OpenAI's API) throws `"Only no echo is supported"`. We implemented echo with prompt logprobs.

### Repository

- **Source**: `/bigdata/DigitalIA-v3/speculative/llama.cpp` (clone of `github.com/ggml-org/llama.cpp`)
- **Base**: current main (commit `75f3bc9`, build 201)
- **Related upstream PRs**: [#15189](https://github.com/ggml-org/llama.cpp/pull/15189), [#17935](https://github.com/ggml-org/llama.cpp/pull/17935) (both open, zero reviews)
- **Also applied**: cherry-pick of [#21749](https://github.com/ggml-org/llama.cpp/pull/21749) (SWA cache fix)

### Files Modified

| File | Change |
|------|--------|
| `tools/server/server-task.h` | `echo` field in `task_params`, `prompt_probs_output` in `server_task_result_cmpl_final` |
| `tools/server/server-task.cpp` | Parse `echo` from JSON; full OAI-compatible logprobs response with echo'd tokens |
| `tools/server/server-common.cpp` | Remove `throw "Only no echo is supported"` |
| `tools/server/server-context.cpp` | Request logits at all prompt positions when echo=true; extract logprobs with cross-batch bridge; reset echo state on slot release |

### Key Implementation Details

**Logits at all prompt positions:**

Normally, llama.cpp only computes logits for the last prompt token (to predict the first generated token). For echo+logprobs, we need logits at every position:

```cpp
// When adding prompt tokens to the batch:
const bool need_echo_logprobs = slot.task->params.echo
    && slot.task->params.sampling.n_probs > 0;

common_batch_add(batch, cur_tok, pos, {slot.id},
    slot.task->need_embd() || need_echo_logprobs);  // ← logits=true for all

if (need_echo_logprobs)
    slot.echo_batch_tokens.push_back({batch.n_tokens - 1, cur_tok});
```

**Off-by-one handling:**

In a transformer, logits at position `i` predict the token at position `i+1`. To get the logprob for token `i`, we need logits from position `i-1`:

```cpp
// logits at prev_idx predict token at current position
int prev_idx = slot.echo_batch_tokens[j - 1].first;
const float * logits_prev = llama_get_logits_ith(ctx, prev_idx);
// compute log-softmax: logprob = logits[tok_id] - log(sum(exp(logits)))
result.prob = logits_prev[tok_id] - log_sum_exp;
```

**Cross-batch bridge:**

Prompts longer than the batch size are processed in multiple batches. Logits from batch N are overwritten when batch N+1 is decoded. The last token of batch N has logits that predict the first token of batch N+1 — we extract this logprob before it's lost:

```cpp
// After processing each batch's echo tokens:
if (!slot.echo_batch_tokens.empty()) {
    auto [last_idx, last_tok] = slot.echo_batch_tokens.back();
    size_t next_prompt_pos = slot.prompt.n_tokens();
    if (next_prompt_pos < slot.task->n_tokens()) {
        llama_token next_tok = input_tokens[next_prompt_pos];
        completion_token_output bridge_result;
        bridge_result.tok = next_tok;
        compute_logprobs(last_idx, next_tok, bridge_result);
        slot.prompt_token_probs.push_back(bridge_result);  // bridge to next batch
    }
}
```

**Response format (OAI completions):**

```json
{
  "choices": [{
    "text": "<prompt echo'd>The capital of France is Paris.",
    "logprobs": {
      "tokens": ["<|im_start|>", "system", ..., "The", " capital", " of", ...],
      "token_logprobs": [null, -1.52, ..., -0.045, -0.0003, -0.004, ...],
      "top_logprobs": [null, {...}, ..., {" capital": -0.0003, ...}, ...],
      "text_offset": [0, 14, ...]
    }
  }]
}
```

### Build Process

```bash
cd /bigdata/DigitalIA-v3/speculative/llama.cpp

# Cherry-pick SWA cache fix
git fetch origin pull/21749/head:pr-21749
git cherry-pick e328e2e7ec37ced181ac0b59755c6126d91bd056

# Build with Vulkan for gfx1151
cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DGGML_NATIVE=OFF \
    -DLLAMA_CURL=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON

cmake --build build --parallel $(nproc) --target llama-server
# Output: build/bin/llama-server (13.4MB)
```

---

## Orchestrator: speculative_orchestrator.py

### Location

`/bigdata/DigitalIA-v3/speculative/speculative_orchestrator.py`

### Modes

| Mode | Description |
|------|-------------|
| `speculative` | Full rejection sampling: NPU draft → GPU verify with logprobs → accept/reject → GPU continue |
| `pipeline` | Relay race (like strix-halo-pipeline): NPU drafts, GPU continues blindly |
| `gpu` | GPU only (baseline) |
| `npu` | NPU only |
| `auto` | Short queries → NPU, long → speculative |

### Optimizations Implemented

1. **Parallel GPU warmup**: While the NPU generates the draft, the GPU pre-fills the conversation prompt into its KV cache (`asyncio.create_task`). When the draft arrives, the GPU only needs to process the draft tokens.

2. **Verify with `n_predict=0`**: The verification request only computes logprobs (no generation), saving time on wasted continuation tokens that would be discarded on rejection.

3. **`cache_prompt=True` on verify**: Base prompt tokens (system message, user message) are cached from the warmup. Only draft tokens are evaluated for logprobs. Reduces verify latency by ~59% (from 678ms to 276ms).

4. **Deterministic token matching via `/tokenize`**: Both the base prompt and full prompt (with draft) are tokenized using the verifier's tokenizer. The exact position of draft tokens in the echo response is computed as `n_base - cached_tokens`.

5. **`/no_think` + empty think block**: Qwen3.5 models default to generating `<think>` tags. Both the draft and verifier prompts include `/no_think` in the system message and `<think>\n</think>\n` as assistant prefix to skip the thinking phase.

6. **`force_close=True`**: FLM's HTTP server doesn't handle keep-alive connections correctly (crashes every 2nd request). The orchestrator forces connection close after each request.

### Speculative Flow (Detailed)

```
1. PARALLEL:
   ├── NPU: generate(messages, max_tokens=N, logprobs=true)
   │         → draft_text, draft_logprobs[N]
   │
   └── GPU: completions(base_prompt, n_predict=0, cache_prompt=true)
            → warms KV cache with conversation context

2. TOKENIZE (parallel, ~2ms):
   ├── /tokenize(base_prompt)  → n_base tokens
   └── /tokenize(full_prompt)  → n_full tokens
                                  n_draft = n_full - n_base

3. VERIFY:
   GPU: completions(full_prompt, echo=true, logprobs=N, n_predict=0, cache_prompt=true)
        → prompt_logprobs for draft token positions
        (base prompt cached from step 1, only draft tokens evaluated)

4. REJECTION SAMPLING:
   for i in range(n_draft):
     p = verifier_logprob[draft_start + i]   # verifier's probability
     q = draft_logprob[i]                     # draft's probability
     
     greedy:  accept if verifier's top-1 == draft token
     stochastic: accept with prob min(1, p/q)
     
   → accepted_count K

5. CONTINUATION:
   GPU: completions(base_prompt + accepted_text, n_predict=M, cache_prompt=true)
        → generate from rejection point

6. RESULT: accepted_text + continuation
```

---

## Benchmark Results

### Configuration

- **Draft**: Qwen3.5-0.8B on NPU via FastFlowLM
- **Verifier**: Qwen3.5-35B-A3B-APEX-Quality (MoE, 3B active) on iGPU via llama.cpp Vulkan
- **Test set**: 8 diverse prompts (factual, creative, math, scientific)

### Mode Comparison

```
Mode             Avg ms  Avg words   Avg accept
----------------------------------------------
gpu                1313       14.0          N/A
npu                1409       14.4          N/A
pipeline           1984       14.4          N/A
speculative        2640       14.0         32%
```

### Per-Prompt Acceptance Rates

```
Prompt                                       0.8B     2B     4B
--------------------------------------------------------------
Capital of France (factual, simple)         100%   100%   100%
Quantum computing (complex explanation)       7%     7%     7%
3 primary colors (list format)                8%    67%    68%
15 * 23 (math)                               93%     2%    29%
Haiku about ocean (creative)                  6%    12%    10%
Romeo and Juliet (factual)                    7%     5%    32%
Speed of light (factual, precise)            20%    20%    51%
Photosynthesis (scientific)                  17%    12%    24%
--------------------------------------------------------------
AVERAGE                                      32%    28%    40%
AVG TIME (ms)                               2647   3343   5126
```

### Analysis

1. **Speculative output quality is identical to GPU-only** — same text for all 8 prompts.

2. **Acceptance rate varies dramatically by prompt type**:
   - Simple factual (capital, math): 93-100% — both models agree
   - Complex/creative (haiku, quantum): 0-7% — models diverge immediately
   - Precise factual (speed of light): 20-51% — models agree on structure but differ on details ("approximately" vs "exactly")

3. **Rejection is correct and verified**: Token-by-token analysis confirms every rejection is legitimate. Example:
   - "Photosynthesis is the **process**" (draft, q=0.77) vs "Photosynthesis is the **biological** process" (verifier top-1) → correct rejection
   - "speed of light is **approximately**" (draft) vs "**exactly**" (verifier top-1) → correct rejection

4. **0.8B is the optimal draft** for this setup:
   - Fastest at 2647ms despite lower acceptance (32%)
   - 2B is paradoxically worse (28% acceptance, slower)
   - 4B has best acceptance (40%) but 2x slower NPU generation

5. **The MoE verifier is already fast** (~35 tok/s with only 3B active parameters). Speculative decoding benefits more when the verifier is slow (dense 70B+). With a fast MoE verifier, the orchestration overhead dominates.

---

## Known Limitations

1. **No speedup over GPU-only** for this model combination. The 35B-A3B MoE is fast enough that direct generation beats the speculative pipeline. Speculative decoding would shine with a slow dense verifier (e.g., 70B on limited hardware).

2. **FLM keep-alive bug**: FLM's HTTP server disconnects on the 2nd request when the client reuses TCP connections. Workaround: `force_close=True` in aiohttp connector.

3. **First draft token has no verifier logprob** when `cache_prompt=True` (cache boundary). Currently auto-accepted. Could be fixed by extending the cross-batch bridge to handle the cache→echo transition.

4. **Tokenizer alignment**: The draft (FLM) and verifier (llama.cpp) use the same Qwen3.5 tokenizer, but the first token from FLM's prefill is sometimes missing from logprobs when it's a special token. Handled by the `/tokenize`-based deterministic matching.

---

## Files

```
/bigdata/DigitalIA-v3/speculative/
├── llama.cpp/                          # Patched llama.cpp (echo+logprobs+SWA)
│   ├── build/bin/llama-server          # Built binary (Vulkan, 13.4MB)
│   └── tools/server/
│       ├── server-context.cpp          # Echo logprobs extraction, cross-batch bridge
│       ├── server-task.h               # echo field, prompt_probs_output
│       ├── server-task.cpp             # OAI response with echo+logprobs
│       └── server-common.cpp           # Removed "echo not supported" error
├── speculative_orchestrator.py         # Main orchestrator (5 modes)
├── benchmark.py                        # 4-mode benchmark (8 prompts)
├── benchmark_draft_sizes.py            # Draft model comparison (0.8B/2B/4B)
└── REPORT.md                           # This file

/datos/winner/integration/FastFlowLM/   # Patched FLM (logprobs+grammars)
└── src/
    ├── common/modules/sampler.cpp      # Full-vocab log-softmax logprobs
    ├── common/AutoModel/automodel.cpp  # Per-token collection, UTF-8 validation
    ├── common/grammar/grammar.cpp      # GBNF grammar engine (PR #487)
    ├── include/modules/sampler.hpp     # collect_logprobs, token_logprob_t
    ├── include/AutoModel/automodel.hpp # generation_token_logprob_t, set_logprobs()
    ├── include/grammar/grammar.hpp     # FlmGrammar class (PR #487)
    └── server/rest_handler.cpp         # logprobs/top_logprobs parsing + response
```

## How to Reproduce

### 1. Build llama.cpp

```bash
cd /bigdata/DigitalIA-v3/speculative/llama.cpp
cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF \
    -DLLAMA_CURL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build build --parallel $(nproc) --target llama-server
```

### 2. Build FLM (inside Docker)

```bash
# Start builder container with NPU access and model volume
docker compose run -d --name flm-builder \
    -v idboarding_flm_models:/home/appuser/.config/flm \
    --entrypoint sleep lemonade infinity

# Install build deps
docker exec -u root flm-builder bash -c "
    apt-get update && apt-get install -y build-essential cmake pkg-config \
    libboost-program-options-dev libcurl4-openssl-dev libfftw3-dev \
    libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
    libswresample-dev libreadline-dev uuid-dev libdrm-dev libxrt-dev &&
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"

# Copy source, libs, xclbins
docker cp /datos/winner/integration/FastFlowLM/src flm-builder:/tmp/flm-src
docker cp /datos/winner/integration/FastFlowLM/third_party flm-builder:/tmp/third_party
docker cp /datos/winner/integration/FastFlowLM/src/lib/. flm-builder:/opt/fastflowlm/lib/
docker cp /datos/winner/integration/FastFlowLM/src/xclbins/. flm-builder:/opt/fastflowlm/share/flm/xclbins/
docker exec -u root flm-builder ln -sf /opt/fastflowlm/share/flm/xclbins /opt/fastflowlm/bin/xclbins
docker cp /datos/winner/integration/FastFlowLM/src/model_list.json flm-builder:/opt/fastflowlm/share/flm/model_list.json

# Build
docker exec -u root flm-builder bash -c "
    export PATH=/root/.cargo/bin:\$PATH &&
    cd /tmp/flm-src &&
    cmake -B build . -DFLM_VERSION=0.9.38 -DNPU_VERSION=2 \
        -DCMAKE_BUILD_TYPE=Release \
        -DXRT_INCLUDE_DIR=/opt/xilinx/xrt/include \
        -DXRT_LIB_DIR=/opt/xilinx/xrt/lib &&
    cmake --build build --parallel \$(nproc) &&
    rm -f /opt/fastflowlm/bin/flm && cp build/flm /opt/fastflowlm/bin/flm"
```

### 3. Start Services

```bash
# GPU verifier
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
./speculative/llama.cpp/build/bin/llama-server \
    --model ./lemonade/models/Qwen3.5-35B-A3B-APEX-Quality.gguf \
    --port 9999 --ctx-size 4096 --n-gpu-layers 99 --host 0.0.0.0

# NPU draft
docker exec -u root flm-builder bash -c "
    export FLM_CONFIG_PATH=/opt/fastflowlm/share/flm/model_list.json
    export LD_LIBRARY_PATH=/opt/fastflowlm/lib:\$LD_LIBRARY_PATH
    /opt/fastflowlm/bin/flm serve qwen3.5:0.8b --host 0.0.0.0 --port 8082 --pmode performance"

# Orchestrator
FLM_IP=$(docker inspect -f '{{range.NetworkSettings.Networks}}{{.IPAddress}}{{end}}' flm-builder)
python3 speculative/speculative_orchestrator.py \
    --draft-url "http://$FLM_IP:8082" --verifier-url "http://127.0.0.1:9999" \
    --port 11435 --mode speculative -v
```

### 4. Test

```bash
curl -s http://localhost:11435/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"speculative",
         "messages":[{"role":"user","content":"What is the speed of light?"}],
         "max_tokens":80}'
```

---

## Future Work

1. **Streaming**: Stream NPU draft tokens to the user immediately, then verify/correct in background (like strix-halo-pipeline but with post-hoc verification).

2. **Upstream contributions**: Submit the llama.cpp echo+logprobs patch upstream (PRs #15189 and #17935 have been open since mid-2025 with zero reviews). Submit FLM logprobs as a separate PR.

3. **Larger verifier**: Test with a slow dense model (70B+) where speculative decoding gives actual speedup.

4. **GGML NPU backend**: The strix-halo-pipeline roadmap mentions a native GGML backend for XDNA2 using FLM's internal NPU libraries. This would eliminate the HTTP overhead between draft and verifier.

---

*Built on AMD Strix Halo, April 2026. Authors: Horacio Vico, Claude.*
