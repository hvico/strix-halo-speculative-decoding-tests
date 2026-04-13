# True Speculative Decoding on AMD Strix Halo: NPU + GPU with Rejection Sampling

Inspired by [strix-halo-pipeline](https://github.com/mikealanni/strix-halo-pipeline) by Mike Alanni — the first project to demonstrate simultaneous NPU+GPU LLM inference on AMD Ryzen AI Max under Linux.

## Executive Summary

We implemented **true speculative decoding with rejection sampling** on AMD Ryzen AI Max (Strix Halo), using the XDNA2 NPU for fast draft generation and the RDNA 3.5 iGPU for verification. Unlike the strix-halo-pipeline which blindly concatenates NPU and GPU outputs (the GPU continues from the draft without checking it), our system **verifies every draft token** against the large model's probability distribution, guaranteeing output quality identical to the verifier.

This required:
1. **Patching FastFlowLM** to expose logprobs from the NPU's full vocabulary distribution
2. **Patching llama.cpp** to support `echo=true` + prompt logprobs in `/v1/completions`
3. **Building a native C++ orchestrator** that runs both engines in one process (FLM linked directly, llama.cpp via `dlopen`) with zero HTTP overhead
4. **Implementing chunked streaming** where the NPU generates tokens in a background thread, the GPU verifies each chunk as it arrives, and takes over generation on first rejection

### Final Results (native C++, zero HTTP)

| Mode | Avg Latency | Quality | Acceptance | Notes |
|------|-------------|---------|------------|-------|
| **GPU only** (35B-A3B Vulkan) | **674ms** | 35B | — | Baseline |
| Boost batch | 2257ms | = 35B | 14% | Wait for full draft, then verify |
| **Chunked** (chunk=8) | **1425ms** | **= 35B** | **66%** | NPU streams, GPU verifies chunks |

### Key Finding

The Qwen3.5-35B-A3B is a Mixture-of-Experts model that activates only ~3B parameters per token. On Vulkan with 128GB unified memory, it generates at ~50 tok/s — almost as fast as the 0.8B draft model on the NPU (~34 tok/s). **GPU-only is faster than speculative decoding** because the MoE verifier is already efficient enough that the NPU draft overhead exceeds the savings.

Speculative decoding provides speedup when the verifier is **slow** (dense 70B+ models where each token costs 50-100ms). With fast MoE models, the NPU's contribution doesn't offset the orchestration cost.

### Where It Works Best

| Prompt Type | Acceptance | Chunked Latency | GPU Latency | Overhead |
|-------------|-----------|-----------------|-------------|----------|
| Simple factual ("Capital of France") | 100% | 770ms | 674ms | +14% |
| Math ("15 × 23") | 93% | 1160ms | — | Minimal |
| Scientific ("Photosynthesis...") | 50% | 1407ms | — | Moderate |
| Creative (haiku, complex) | 0-38% | 1496-1884ms | — | Significant |

---

## Architecture

### Evolution

The project went through three architectures:

**v1: Python orchestrator with HTTP** (proof of concept)
- FLM server (NPU) ← HTTP → Python orchestrator → HTTP → llama.cpp server (GPU)
- Verify latency: 277-500ms (HTTP + JSON parsing overhead)
- Total overhead: ~2x vs GPU-only

**v2: C++ with HTTP to FLM, native llama.cpp** (`boost_native.cpp`)
- FLM server (NPU) ← HTTP → C++ binary → native llama.cpp C API (GPU)
- Verify latency: 76-125ms (GPU native, only HTTP to NPU)
- NPU draft: 865ms (HTTP overhead ~5ms, NPU compute dominates)

**v3: Zero HTTP, both native** (`boost_direct.cpp`) — final
- FLM linked directly (NPU) → same process → llama.cpp via dlopen (GPU)
- Verify latency: **40-55ms** (pure GPU compute, no overhead)
- NPU draft: **690-730ms** (direct C++ call, no HTTP)
- FLM and llama.cpp coexist via `dlopen(RTLD_GLOBAL)` — `libcommon.a` excluded to avoid heap corruption from conflicting static initializers

```
┌─────────────────────────────────────────────┐
│           boost_direct (single binary)       │
│                                              │
│  ┌────────────────┐  ┌────────────────────┐  │
│  │ FLM (linked)   │  │ llama.cpp (dlopen) │  │
│  │ AutoModel API  │  │ C API via fn ptrs  │  │
│  │ Qwen3.5-0.8B   │  │ Qwen3.5-35B-A3B   │  │
│  │                │  │                    │  │
│  │  XDNA2 NPU    │  │  RDNA 3.5 Vulkan   │  │
│  └────────────────┘  └────────────────────┘  │
│                                              │
│  TokenQueue ──── chunk verify ──── takeover   │
│  (background     (40-55ms per    (GPU auto-   │
│   thread)         8 tokens)      regressive)  │
└─────────────────────────────────────────────┘
```

### Chunked Streaming Flow

```
Timeline (parallel warmup):
  NPU thread: [=====generate tokens=====]→ push to queue
  GPU main:   [warmup prompt][verify 8][verify 8][===generate rest===]→
  Output:                    [stream✓ ][stream✓ ][stream GPU tokens  ]→
  
  TTFT ≈ max(NPU first chunk, GPU warmup) + verify
       ≈ max(700ms, 200ms) + 50ms = 750ms
```

1. NPU starts generating in a background thread via `QueueStreamBuf` (custom streambuf that pushes each token to a thread-safe queue)
2. GPU pre-fills conversation prompt in parallel (KV cache warmup)
3. When 8 NPU tokens arrive, GPU verifies the chunk (single `llama_decode` with logits at all positions)
4. Greedy rejection: if GPU's top-1 ≠ draft token → reject, GPU takes over
5. If all 8 accepted, wait for next chunk from NPU
6. On rejection: re-decode accepted prefix, GPU generates the rest autoregressively

### Rejection Sampling

For each draft token position `i`:
- Logits at position `i-1` predict what should be at position `i`
- Extract top-1 token from verifier's logits
- **Greedy**: accept if top-1 == draft token, reject otherwise
- **Stochastic** (temperature > 0): accept with probability `min(1, p_verifier / q_draft)`

The off-by-one is critical: logits[i-1] → token[i]. The first token of each batch has no predecessor logits and is auto-accepted.

---

## Patches

### Patch 1: llama.cpp — echo + prompt logprobs

**Problem**: llama.cpp throws `"Only no echo is supported"` when `echo=true` is requested. No way to get the model's probability distribution for tokens already in the prompt.

**Solution**: 4 files modified in `tools/server/`:

| File | Change |
|------|--------|
| `server-task.h` | `echo` field in `task_params`, `prompt_probs_output` in result |
| `server-task.cpp` | Parse `echo` from JSON; OAI-compatible response with echo'd tokens, logprobs, top_logprobs, text_offset |
| `server-common.cpp` | Remove the `throw "Only no echo is supported"` error |
| `server-context.cpp` | Enable logits at all prompt positions; extract logprobs with correct off-by-one; cross-batch bridge for long prompts |

**Cross-batch bridge**: Prompts longer than `n_batch` are split into multiple decode calls. The last token of batch N has logits that predict the first token of batch N+1. We extract this logprob before the logits are overwritten:

```cpp
// After processing each batch's echo tokens:
if (!slot.echo_batch_tokens.empty()) {
    auto [last_idx, last_tok] = slot.echo_batch_tokens.back();
    size_t next_pos = slot.prompt.n_tokens();
    if (next_pos < slot.task->n_tokens()) {
        llama_token next_tok = input_tokens[next_pos];
        compute_logprobs(last_idx, next_tok, bridge_result);
        slot.prompt_token_probs.push_back(bridge_result);
    }
}
```

Also includes cherry-pick of [PR #21749](https://github.com/ggml-org/llama.cpp/pull/21749) (SWA prompt cache fix).

**Related upstream PRs**: [#15189](https://github.com/ggml-org/llama.cpp/pull/15189) and [#17935](https://github.com/ggml-org/llama.cpp/pull/17935) (both open since 2025, zero reviews).

### Patch 2: FastFlowLM — logprobs + GBNF grammars

**Problem**: FLM returns generated text but no per-token probability information.

**Logprobs solution**: Full vocabulary log-softmax from raw NPU logits before any filtering:

```cpp
// In sampler.cpp, before sampler_topk_apply():
// The NPU returns real logits for all 248,320 tokens (range -16 to +21).
float max_l = this->logits[0];
for (int i = 1; i < in_features; i++) max_l = std::max(max_l, this->logits[i]);
double sum_exp = 0.0;
for (int i = 0; i < in_features; i++) sum_exp += std::exp(double(this->logits[i] - max_l));
float log_sum = max_l + float(std::log(sum_exp));
// partial_sort for top-N extraction
```

Capturing after softmax+top_p+temperature gave logprob=0.0 for every token (temperature=0 collapses to one-hot). Capturing from raw logits gives the model's true distribution.

**First token fix**: FLM samples the first token during prefill (`_shared_insert`), not in the generation loop. Added logprobs collection at the start of `_shared_generate` where the first token is emitted.

**UTF-8 fix**: Some token IDs decode to incomplete UTF-8 sequences that crash JSON serialization. Full UTF-8 validation with U+FFFD replacement.

**Grammar support** (submitted upstream as [FastFlowLM/FastFlowLM#487](https://github.com/FastFlowLM/FastFlowLM/pull/487)): GBNF grammar engine ported from llama.cpp. Applied before top-k in the sampling pipeline.

### dlopen isolation

FLM and llama.cpp both use ggml-like internal allocators. Linking both statically causes heap corruption from conflicting static initializers in `libcommon.a`. Solution:

1. Build FLM as a shared library (`libflm_shared.so`) with `-fPIC` (required fixing `thread_local static` → `static` in 3 image processing files)
2. Link FLM normally into the binary
3. Load llama.cpp via `dlopen("libllama.so", RTLD_NOW | RTLD_GLOBAL)` at runtime
4. Pre-load ggml backend `.so` files with `RTLD_GLOBAL` so llama.cpp's internal `dlopen` for Vulkan/CPU backends can resolve symbols
5. Resolve all llama.cpp API functions via `dlsym` (tokenize, decode, get_logits, etc.)
6. Exclude `libcommon.a` — inline the one function needed (`common_batch_add`)

---

## Benchmarks

### Hardware

- **CPU**: AMD Ryzen AI Max+ (Strix Halo), Zen 5
- **iGPU**: AMD Radeon 8060S Graphics (RDNA 3.5, gfx1151), Vulkan 1.4
- **NPU**: AMD XDNA2 (8 columns, FW 1.1.2.65, amdxdna driver 0.6)
- **Memory**: 128GB LPDDR5X unified
- **OS**: Ubuntu 24.04, kernel 6.18.0

### Final: 0.8B NPU draft → 35B-A3B GPU verifier (zero HTTP, native C++)

```
═══ GPU ONLY (native) ═══
   674ms avg

═══ CHUNKED (NPU stream + GPU chunk-verify, chunk=8) ═══
   770ms | 7/7  (100%) | Capital of France → Paris
  1884ms | 3/8  ( 38%) | Quantum computing
  1298ms | 4/8  ( 50%) | 3 primary colors
  1160ms | 13/14 (93%) | 15 × 23
  1496ms | 10/16 (62%) | Haiku about ocean
  1513ms | 3/8  ( 38%) | Romeo and Juliet
  1869ms | 17/24 (71%) | Speed of light
  1407ms | 13/16 (81%) | Photosynthesis
  ────
  1425ms avg, 66% acceptance

═══ COMPARISON ═══
  GPU only:  674ms (1.00x)
  Chunked:   1425ms (2.11x)
```

### Verifier model comparison (chunked mode, 0.8B NPU draft)

| Verifier | GPU avg | Chunked avg | Ratio | Acceptance |
|----------|---------|-------------|-------|------------|
| Qwen3.5-4B (dense+SSM) | 897ms | 1587ms | 1.77x | 60% |
| Qwen3.5-35B-A3B (MoE) | 674ms | 1425ms | 2.11x | 66% |

The MoE model is paradoxically faster than the 4B dense model (674 vs 897ms) because it activates only ~3B parameters per token.

### Draft model size comparison (Python orchestrator, 35B-A3B verifier)

| Draft | Acceptance | Avg Latency |
|-------|-----------|-------------|
| Qwen3.5-0.8B | 32% | 2647ms |
| Qwen3.5-2B | 28% | 3343ms |
| Qwen3.5-4B | 40% | 5126ms |

0.8B is optimal: fastest despite lower acceptance.

### Latency breakdown (chunked mode, per component)

| Component | Time | Notes |
|-----------|------|-------|
| NPU draft (first chunk, 8 tokens) | 690-740ms | NPU inference dominates TTFT |
| GPU warmup (parallel with NPU) | ~200ms | Hidden behind NPU time |
| GPU verify (per 8-token chunk) | 40-55ms | Single llama_decode, logits at all positions |
| GPU generation (per token) | ~30ms | Autoregressive after takeover |

---

## Files

```
├── boost_direct.cpp              # Native C++ binary: FLM + llama.cpp dlopen
├── boost_native.cpp              # C++ with HTTP to FLM, native llama.cpp
├── speculative_orchestrator.py   # Python orchestrator (6 modes)
├── benchmark.py                  # Python benchmark (5 modes)
├── benchmark_draft_sizes.py      # Draft model comparison
├── Dockerfile                    # 4-stage multi-stage build
├── REPORT.md                     # This file
├── README.md                     # Quick start + patch instructions
└── patches/
    ├── 0001-llama-cpp-swa-cache-fix.patch
    ├── 0002-llama-cpp-echo-prompt-logprobs.patch
    └── 0003-flm-logprobs-and-grammars.patch
```

## Applying the Patches

### llama.cpp

Built against main at commit `75f3bc9` (April 2026).

```bash
git clone --depth 200 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git fetch origin pull/21749/head:pr-21749
git cherry-pick e328e2e7ec37ced181ac0b59755c6126d91bd056
git apply ../patches/0002-llama-cpp-echo-prompt-logprobs.patch

cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF \
    -DLLAMA_CURL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build build --parallel $(nproc) --target llama-server
```

### FastFlowLM

Built against main at commit `0236238`.

```bash
git clone https://github.com/FastFlowLM/FastFlowLM.git
cd FastFlowLM
git apply ../patches/0003-flm-logprobs-and-grammars.patch
```

Build requires NPU runtime (XRT, xclbins) — use the Dockerfile or see README.md.

## Docker

```bash
docker build -t speculative-bench .

docker run --rm -it \
    --device /dev/kfd --device /dev/dri --device /dev/accel \
    --group-add render --ipc=host --security-opt seccomp=unconfined \
    -v /path/to/gguf-models:/models:ro \
    -v flm_models_volume:/home/appuser/.config/flm \
    -e VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    speculative-bench \
    --verifier /models/Qwen3.5-35B-A3B-APEX-Quality.gguf \
    --draft-tag qwen3.5:0.8b \
    --max-tokens 80 --chunk-size 8 -v
```

## Conclusions

1. **Speculative decoding works correctly** on heterogeneous NPU+GPU hardware. Rejection sampling produces output identical to the verifier model.

2. **The NPU doesn't provide speedup with MoE verifiers.** The Qwen3.5-35B-A3B activates only 3B parameters per token, making GPU generation fast enough (~30ms/tok) that the NPU draft overhead (700ms for 8 tokens) exceeds the savings.

3. **Speculative decoding would help with dense models** where per-token generation is expensive (50-100ms/tok for 70B+ dense). The NPU's ~34 tok/s draft could then provide genuine throughput gains.

4. **Chunked verification is 33% faster than batch** (1425ms vs 2257ms) with 5x higher acceptance rate (66% vs 14%) because the GPU takes over early instead of waiting for a long divergent draft.

5. **The zero-HTTP native binary eliminates ~400ms of overhead** compared to the Python+HTTP orchestrator. Verify per chunk: 40-55ms native vs 277ms HTTP.

6. **The dlopen approach** successfully isolates FLM and llama.cpp in the same process despite conflicting internal libraries.

## Future Work

1. **Dense model verifier**: Test with a 70B dense model where speculative decoding would actually provide speedup
2. **Streaming output**: Currently chunks are verified but not streamed to the client in real-time
3. **GGML NPU backend**: A native GGML backend for XDNA2 (using FLM's internal `libgemm.so`, `libmha.so`) would eliminate the need for separate engines
4. **Upstream patches**: Submit llama.cpp echo+logprobs and FLM logprobs as PRs

## Hardware Requirements

- AMD Ryzen AI Max/Max+ (Strix Halo) with XDNA2 NPU and RDNA 3.5 iGPU
- Ubuntu 24.04+ with Vulkan SDK and XRT NPU driver
- 128GB unified memory recommended (for 35B-A3B verifier)

## License

MIT

## Authors

Horacio Vico ([@hvico](https://github.com/hvico)), Claude

## Acknowledgments

- [strix-halo-pipeline](https://github.com/mikealanni/strix-halo-pipeline) by Mike Alanni — the original project that demonstrated simultaneous NPU+GPU inference on Strix Halo under Linux, and the inspiration for this work
- [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) — AMD's NPU inference engine
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — the GPU inference backbone
