# Speculative Decoding: NPU (FLM) + GPU (llama.cpp) in one binary
# Builds boost_direct with zero HTTP overhead.
#
# Build:
#   docker build -t speculative-bench .
#
# Run:
#   docker run --rm -it \
#     --device /dev/kfd --device /dev/dri --device /dev/accel \
#     --group-add render --ipc=host --security-opt seccomp=unconfined \
#     -v /path/to/models:/models:ro \
#     -v flm_models_volume:/home/appuser/.config/flm \
#     -e VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
#     speculative-bench \
#     --verifier /models/Qwen3.5-35B-A3B-APEX-Quality.gguf \
#     --draft-tag qwen3.5:0.8b \
#     --max-tokens 80 --chunk-size 8 -v

ARG FLM_VERSION=0.9.38
ARG LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_CPP_SWA_COMMIT=e328e2e7ec37ced181ac0b59755c6126d91bd056

# ═══════════════════════════════════════════════════════════════════════
# Stage 1: Build llama.cpp with Vulkan + echo/logprobs patches
# ═══════════════════════════════════════════════════════════════════════
FROM ubuntu:24.04 AS llama-builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git patchelf \
    vulkan-tools mesa-vulkan-drivers libvulkan-dev \
    && rm -rf /var/lib/apt/lists/*

# Install LunarG Vulkan SDK for shader compiler
RUN apt-get update && apt-get install -y --no-install-recommends \
    glslang-tools spirv-tools \
    && rm -rf /var/lib/apt/lists/*

ARG LLAMA_CPP_REPO
ARG LLAMA_CPP_SWA_COMMIT

WORKDIR /build
RUN git clone --depth 200 ${LLAMA_CPP_REPO} llama.cpp

WORKDIR /build/llama.cpp

# Apply SWA cache fix (PR #21749)
RUN git fetch origin pull/21749/head:pr-21749 \
    && git cherry-pick ${LLAMA_CPP_SWA_COMMIT}

# Apply echo + prompt logprobs patch
COPY patches/0002-llama-cpp-echo-prompt-logprobs.patch /tmp/
RUN git apply /tmp/0002-llama-cpp-echo-prompt-logprobs.patch

# Build with Vulkan
RUN cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DGGML_NATIVE=OFF \
    -DLLAMA_CURL=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    && cmake --build build --parallel $(nproc) --target llama-server

# Stage output: libs + headers
RUN mkdir -p /opt/llama-cpp/lib /opt/llama-cpp/include \
    && cp build/bin/libllama.so.*       /opt/llama-cpp/lib/ \
    && cp build/bin/libggml-base.so.*   /opt/llama-cpp/lib/ \
    && cp build/bin/libggml.so.*        /opt/llama-cpp/lib/ \
    && cp build/bin/libggml-cpu.so.*    /opt/llama-cpp/lib/ \
    && cp build/bin/libggml-vulkan.so.* /opt/llama-cpp/lib/ \
    && cp build/bin/llama-server        /opt/llama-cpp/ \
    && cp build/common/libcommon.a      /opt/llama-cpp/lib/ \
    && cp include/llama.h               /opt/llama-cpp/include/ \
    && cp ggml/include/*.h              /opt/llama-cpp/include/ \
    # Create symlinks
    && cd /opt/llama-cpp/lib \
    && for f in *.so.*.*.*; do \
         base=${f%%.*}; \
         ln -sf $f ${base}.so.0; \
         ln -sf ${base}.so.0 ${base}.so; \
       done \
    # Fix RPATH
    && for f in *.so.*.*.*; do \
         patchelf --set-rpath '/opt/llama-cpp/lib:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu' $f; \
       done

# ═══════════════════════════════════════════════════════════════════════
# Stage 2: Build FLM shared library with logprobs + grammar patches
# ═══════════════════════════════════════════════════════════════════════
FROM ubuntu:24.04 AS flm-builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake pkg-config git curl ca-certificates \
    libboost-program-options-dev libcurl4-openssl-dev libfftw3-dev \
    libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
    libswresample-dev libreadline-dev uuid-dev libdrm-dev \
    && rm -rf /var/lib/apt/lists/*

# Install XRT dev
RUN apt-get update && add-apt-repository -y ppa:amd-team/xrt \
    && apt-get install -y --no-install-recommends libxrt-dev libxrt-npu2 \
    && rm -rf /var/lib/apt/lists/* \
    || true

# Rust (needed for tokenizers-cpp)
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

ARG FLM_VERSION

# Install stock FLM deb (for NPU kernel libs, xclbins, model_list.json)
RUN apt-get update \
    && wget -q https://github.com/FastFlowLM/FastFlowLM/releases/download/v${FLM_VERSION}/fastflowlm_${FLM_VERSION}_ubuntu24.04_amd64.deb -O /tmp/flm.deb \
    && apt-get install -y --no-install-recommends \
        libavcodec60 libavformat60 libavutil58 libswresample4 libswscale7 \
        libboost-program-options1.83.0 libfftw3-single3 \
    && dpkg -i /tmp/flm.deb \
    && rm /tmp/flm.deb \
    && rm -rf /var/lib/apt/lists/*

# Clone FLM source and apply patches
RUN git clone https://github.com/FastFlowLM/FastFlowLM.git /tmp/flm
COPY patches/0003-flm-logprobs-and-grammars.patch /tmp/
WORKDIR /tmp/flm
RUN git apply /tmp/0003-flm-logprobs-and-grammars.patch

# Fix thread_local static for PIC build
RUN sed -i 's/static thread_local std::vector<float> patch_vector_scratch/static std::vector<float> patch_vector_scratch/g' \
    src/common/AutoModel/modeling_qwen3vl_image.cpp \
    src/common/AutoModel/modeling_qwen3_5vl_image.cpp \
    src/common/AutoModel/modeling_qwen2vl_image.cpp 2>/dev/null || true

# Build FLM with PIC
WORKDIR /tmp/flm/src
RUN cmake -B build . \
    -DFLM_VERSION=${FLM_VERSION} -DNPU_VERSION=2 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS='-fPIC -O2 -mavx -mavx2' \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DXRT_INCLUDE_DIR=/opt/xilinx/xrt/include \
    -DXRT_LIB_DIR=/opt/xilinx/xrt/lib \
    && sed -i 's/-fPIE//g' build/CMakeFiles/flm.dir/flags.make \
    && find common src server runner pull -name '*.cpp' -exec touch {} \; \
    && cmake --build build --target flm --parallel $(nproc)

# Create shared library (exclude main.cpp)
RUN cd build && g++ -shared -fPIC -o /opt/fastflowlm/lib/libflm_shared.so \
    $(find CMakeFiles/flm.dir -name '*.o' | grep -v main.cpp.o) \
    -L /opt/fastflowlm/lib -L tokenizers-cpp -Wl,--no-as-needed \
    -lxrt_coreutil -lq4_npu_eXpress -lllama_npu -lqwen2_npu -lqwen2vl_npu \
    -lqwen3_npu -lqwen3vl_npu -lqwen3_5vl_npu -lgemma_npu -lgemma_text_npu \
    -lgemma4e_npu -lgpt_oss_npu -lwhisper_npu -lgemma_embedding -llfm2_npu \
    -lphi4_npu -lnanbeige_npu -ldequant -lgemm -llm_head -lmha -laiebu \
    -ltokenizers_cpp -ltokenizers_c \
    -lfftw3 -lfftw3f -lfftw3l -lavcodec -lavformat -lavutil -lswscale -lswresample \
    -ldl -lpthread

# Also copy NPU libs and xclbins from source (newer than .deb)
RUN cp -f src/lib/*.so /opt/fastflowlm/lib/ 2>/dev/null || true
RUN cp -r src/xclbins/* /opt/fastflowlm/share/flm/xclbins/ 2>/dev/null || true
RUN cp src/model_list.json /opt/fastflowlm/share/flm/model_list.json

# ═══════════════════════════════════════════════════════════════════════
# Stage 3: Build boost_direct binary
# ═══════════════════════════════════════════════════════════════════════
FROM flm-builder AS boost-builder

COPY --from=llama-builder /opt/llama-cpp /opt/llama-cpp

COPY boost_direct.cpp /tmp/

RUN g++ -std=c++20 -O2 -mavx -mavx2 \
    -DDISABLE_ABI_CHECK=1 -D__FLM_VERSION__='"0.9.38"' -D__NPU_VERSION__='"2"' -fPIC \
    -o /opt/speculative/boost_direct /tmp/boost_direct.cpp \
    -I /tmp/flm/src/include -I /tmp/flm/src/common -I /tmp/flm/src/server \
    -I /tmp/flm/src/runner -I /tmp/flm/src/pull -I /opt/xilinx/xrt/include \
    -I /opt/llama-cpp/include \
    -L /opt/llama-cpp/lib -L /opt/fastflowlm/lib -Wl,--no-as-needed \
    -lflm_shared -lxrt_coreutil -lcurl -lboost_program_options -lreadline -ldl -lpthread \
    -Wl,-rpath,/opt/llama-cpp/lib:/opt/fastflowlm/lib

# ═══════════════════════════════════════════════════════════════════════
# Stage 4: Runtime image
# ═══════════════════════════════════════════════════════════════════════
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Runtime deps only
RUN apt-get update && apt-get install -y --no-install-recommends \
    vulkan-tools mesa-vulkan-drivers libvulkan1 \
    libcurl4 libboost-program-options1.83.0 libreadline8 \
    libavcodec60 libavformat60 libavutil58 libswresample4 libswscale7 \
    libfftw3-single3 libfftw3-double3 libfftw3-long3 \
    && rm -rf /var/lib/apt/lists/*

# XRT runtime
RUN apt-get update && apt-get install -y software-properties-common \
    && add-apt-repository -y ppa:amd-team/xrt \
    && apt-get install -y --no-install-recommends libxrt-npu2 \
    && rm -rf /var/lib/apt/lists/* \
    || true

# Copy built artifacts
COPY --from=llama-builder /opt/llama-cpp /opt/llama-cpp
COPY --from=boost-builder /opt/fastflowlm /opt/fastflowlm
COPY --from=boost-builder /opt/speculative /opt/speculative

# Symlink xclbins where FLM expects them (relative to binary location)
RUN ln -sf /opt/fastflowlm/share/flm/xclbins /opt/fastflowlm/bin/xclbins \
    && ln -sf /opt/fastflowlm/share/flm/xclbins /opt/speculative/xclbins

# Also include the llama-server for standalone use
COPY --from=llama-builder /opt/llama-cpp/llama-server /opt/llama-cpp/

ENV LD_LIBRARY_PATH=/opt/llama-cpp/lib:/opt/fastflowlm/lib
ENV HOME=/home/appuser

# Non-root user with render group access for NPU
RUN useradd -m -u 1000 -G render -d /home/appuser appuser
USER appuser

ENTRYPOINT ["/opt/speculative/boost_direct"]
CMD ["--help"]
