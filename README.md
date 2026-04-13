# True Speculative Decoding on AMD Strix Halo: NPU + GPU

Implements **rejection sampling** between a fast draft model on the XDNA2 NPU (via [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM)) and a precise verifier model on the RDNA 3.5 iGPU (via [llama.cpp](https://github.com/ggml-org/llama.cpp) Vulkan). Every draft token is verified against the large model's probability distribution — output quality is **identical to the verifier**.

This builds on the idea from [strix-halo-pipeline](https://github.com/mikealanni/strix-halo-pipeline), but replaces the blind relay-race approach with actual verification.

## How It Works

```
1. NPU generates draft tokens with logprobs         (Qwen3.5-0.8B, ~34 tok/s)
2. GPU evaluates draft via echo+prompt_logprobs      (Qwen3.5-35B-A3B, one forward pass)
3. Rejection sampling: accept where p_verifier ≥ p_draft
4. GPU continues from rejection point                (quality = verifier)
```

For each draft token *i*:
- **Greedy** (temp=0): accept if verifier's top-1 == draft token
- **Stochastic** (temp>0): accept with probability min(1, p_verifier/p_draft)

## Results

Tested on AMD Ryzen AI Max+ (Strix Halo), 128GB LPDDR5X, Ubuntu 24.04.

### Mode Comparison (0.8B draft → 35B-A3B verifier)

| Mode | Avg Latency | Output Quality | Acceptance Rate |
|------|-------------|----------------|-----------------|
| GPU only (35B-A3B) | 1313ms | 35B | — |
| NPU only (0.8B) | 1409ms | 0.8B | — |
| Pipeline (no verification) | 1984ms | 0.8B→35B mixed | — |
| **Speculative** | **2640ms** | **= 35B** | **32%** |

### Draft Model Size Comparison

| Draft | Acceptance Rate | Avg Latency |
|-------|----------------|-------------|
| Qwen3.5-0.8B | 32% | 2647ms |
| Qwen3.5-2B | 28% | 3343ms |
| Qwen3.5-4B | 40% | 5126ms |

### Per-Prompt Acceptance (0.8B draft)

| Prompt | Rate | Why |
|--------|------|-----|
| Capital of France | 100% | Simple factual — both models agree |
| 15 × 23 | 93% | Math — deterministic answer |
| Speed of light | 20% | Draft says "approximately", verifier says "exactly" |
| Quantum computing | 7% | Models diverge on wording immediately |
| Haiku | 6% | Creative — inherently divergent |

## What We Patched

Neither llama.cpp nor FastFlowLM expose logprobs through their HTTP APIs. We patched both.

### Patch 1: llama.cpp — echo + prompt logprobs

Adds `echo=true` support to `/v1/completions`, returning logprobs for every prompt token. This is the feature requested in [ggml-org/llama.cpp#15189](https://github.com/ggml-org/llama.cpp/pull/15189) and [#17935](https://github.com/ggml-org/llama.cpp/pull/17935) (both open since 2025, zero reviews).

**Changes:**
- Enable logits at all prompt token positions when `echo=true`
- Compute log-softmax with correct off-by-one (logits[i-1] → logprob[i])
- Cross-batch bridge: preserve logprobs across batch boundaries for long prompts
- OAI-compatible response: `tokens`, `token_logprobs`, `top_logprobs`, `text_offset`
- Also includes cherry-pick of [PR #21749](https://github.com/ggml-org/llama.cpp/pull/21749) (SWA prompt cache fix)

### Patch 2: FastFlowLM — logprobs from NPU + GBNF grammars

Adds logprobs and grammar-constrained decoding to FastFlowLM's API.

**Logprobs changes:**
- Full vocabulary log-softmax from raw NPU logits (248K tokens) before any filtering
- First token capture (sampled during prefill, not in generate loop)
- UTF-8 validation for token text serialization
- OpenAI-compatible `logprobs` response for both `/v1/chat/completions` and `/v1/completions`

**Grammar changes** (submitted upstream as [FastFlowLM/FastFlowLM#487](https://github.com/FastFlowLM/FastFlowLM/pull/487)):
- GBNF grammar engine ported from llama.cpp (parser + pushdown automaton)
- Applied before top-k in the sampling pipeline
- Zero overhead when unused

## Applying the Patches

### llama.cpp

Patches were built against llama.cpp main at commit `75f3bc9` (April 2026). The server file structure is `tools/server/server-{context,task,common}.cpp`.

```bash
git clone --depth 200 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# 1. SWA prompt cache fix (cherry-pick from PR #21749)
git fetch origin pull/21749/head:pr-21749
git cherry-pick e328e2e7ec37ced181ac0b59755c6126d91bd056

# 2. Echo + prompt logprobs
git apply ../patches/0002-llama-cpp-echo-prompt-logprobs.patch

# 3. Build with Vulkan
cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DGGML_NATIVE=OFF \
    -DLLAMA_CURL=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON
cmake --build build --parallel $(nproc) --target llama-server
```

If the patch doesn't apply cleanly (upstream moves fast), the changes are in 4 files:
- `tools/server/server-task.h` — add `echo` to `task_params`, `prompt_probs_output` to result struct
- `tools/server/server-task.cpp` — parse `echo`, build OAI logprobs response with echo'd tokens
- `tools/server/server-common.cpp` — remove `throw "Only no echo is supported"`
- `tools/server/server-context.cpp` — request logits at all prompt positions, extract logprobs with cross-batch bridge

### FastFlowLM

Patch built against FastFlowLM main at commit `0236238`.

```bash
git clone https://github.com/FastFlowLM/FastFlowLM.git
cd FastFlowLM

# Apply logprobs + grammar patch
git apply ../patches/0003-flm-logprobs-and-grammars.patch

# Build (inside Docker container with NPU runtime — see REPORT.md)
cd src
cmake -B build . \
    -DFLM_VERSION=0.9.38 -DNPU_VERSION=2 \
    -DCMAKE_BUILD_TYPE=Release \
    -DXRT_INCLUDE_DIR=/opt/xilinx/xrt/include \
    -DXRT_LIB_DIR=/opt/xilinx/xrt/lib
cmake --build build --parallel $(nproc)
```

**Important**: NPU kernel libraries (`src/lib/*.so`) and xclbin files (`src/xclbins/`) must come from the source repo, not from the .deb package. The .deb v0.9.35 libraries segfault with Qwen3.5 models.

## Running

```bash
# 1. GPU verifier (llama.cpp with Vulkan)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
./llama.cpp/build/bin/llama-server \
    --model Qwen3.5-35B-A3B-APEX-Quality.gguf \
    --port 9999 --ctx-size 4096 --n-gpu-layers 99

# 2. NPU draft (FastFlowLM)
flm serve qwen3.5:0.8b --host 0.0.0.0 --port 8082 --pmode performance

# 3. Orchestrator
python3 speculative_orchestrator.py \
    --draft-url http://localhost:8082 \
    --verifier-url http://localhost:9999 \
    --port 11435 --mode speculative -v

# 4. Query (OpenAI-compatible)
curl http://localhost:11435/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"speculative",
         "messages":[{"role":"user","content":"What is the speed of light?"}],
         "max_tokens":80}'
```

Available models: `speculative`, `pipeline`, `gpu`, `npu`, `auto`

## Orchestrator Optimizations

- **Parallel GPU warmup**: GPU pre-fills conversation prompt while NPU generates draft
- **`cache_prompt=True` on verify**: Base prompt cached, only draft tokens evaluated (~59% faster verify)
- **`n_predict=0` on verify**: Logprobs only, no wasted generation
- **Deterministic token matching**: `/tokenize` endpoint for exact draft position in echo response
- **`force_close=True`**: Workaround for FLM HTTP keep-alive bug

## Files

```
├── speculative_orchestrator.py     # Orchestrator (5 modes, rejection sampling)
├── benchmark.py                    # 4-mode benchmark
├── benchmark_draft_sizes.py        # Draft model comparison (0.8B/2B/4B)
├── REPORT.md                       # Detailed technical report
├── patches/
│   ├── 0001-llama-cpp-swa-cache-fix.patch       # Cherry-pick of PR #21749
│   ├── 0002-llama-cpp-echo-prompt-logprobs.patch # echo=true + prompt logprobs
│   └── 0003-flm-logprobs-and-grammars.patch      # FLM logprobs + GBNF grammars
└── README.md
```

## Hardware Requirements

- AMD Ryzen AI Max/Max+ (Strix Halo) with XDNA2 NPU and RDNA 3.5 iGPU
- Ubuntu 24.04+ with Vulkan SDK and XRT NPU driver
- 128GB unified memory recommended (for 35B-A3B verifier)

## License

MIT

## Authors

Horacio Vico ([@hvico](https://github.com/hvico)), Claude
