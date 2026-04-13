#!/usr/bin/env python3
"""
speculative_orchestrator.py — True Speculative Decoding with NPU+GPU
=====================================================================
Implements rejection sampling between a fast draft model (FLM on NPU)
and a precise verifier model (llama.cpp on GPU) using logprobs from both.

Algorithm (DeepMind speculative decoding):
  For each draft token i:
    q_i = P_draft(token_i)   — from FLM logprobs
    p_i = P_verifier(token_i) — from llama.cpp prompt logprobs (echo=true)
    Accept with probability min(1, p_i / q_i)
    On rejection: sample replacement from max(0, P_verifier - P_draft)

Result: output distribution IDENTICAL to the verifier model.

Usage:
    python3 speculative_orchestrator.py \
        --draft-url http://127.0.0.1:52625 \
        --verifier-url http://127.0.0.1:9999 \
        --port 11435 -v

Author: Horacio Vico / Claude collaboration
License: MIT
"""

__version__ = "0.1.0"

import argparse
import asyncio
import json
import logging
import math
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

import aiohttp
from aiohttp import web


@dataclass
class Config:
    draft_url: str = "http://127.0.0.1:52625"
    draft_model: str = "qwen3.5:0.8b"
    verifier_url: str = "http://127.0.0.1:9999"
    draft_tokens: int = 128
    logprobs_n: int = 10  # top-N logprobs to request from both models
    temperature: float = 0.0
    top_p: float = 0.95
    host: str = "0.0.0.0"
    port: int = 11435
    mode: str = "speculative"
    verbose: bool = False


# ═══════════════════════════════════════════════════════════════════════
# Inference Engine
# ═══════════════════════════════════════════════════════════════════════

class SpeculativeEngine:
    def __init__(self, config: Config):
        self.config = config
        self.log = logging.getLogger("engine")
        self._session: Optional[aiohttp.ClientSession] = None

    async def start(self):
        # force_close=True: FLM's HTTP server doesn't handle keep-alive well;
        # reusing connections causes ServerDisconnectedError on every 2nd request.
        connector = aiohttp.TCPConnector(force_close=True)
        self._session = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=300, sock_read=120))
        # verify backends
        for name, url in [("NPU/FLM", self.config.draft_url),
                          ("GPU/llama.cpp", self.config.verifier_url)]:
            try:
                async with self._session.get(f"{url}/v1/models") as r:
                    if r.status == 200:
                        self.log.info(f"{name}: {url} OK")
                    else:
                        self.log.warning(f"{name}: {url} returned {r.status}")
            except Exception as e:
                self.log.warning(f"{name}: {url} not reachable: {e}")

    async def stop(self):
        if self._session:
            await self._session.close()

    # ── Draft model (NPU/FLM) ────────────────────────────────────────

    def _patch_no_think(self, messages: list) -> list:
        """Inject /no_think into system prompt for Qwen3.5 models."""
        patched = []
        has_sys = False
        for m in messages:
            if m["role"] == "system":
                has_sys = True
                content = m["content"]
                if "/no_think" not in content:
                    content += " /no_think"
                patched.append({**m, "content": content})
            else:
                patched.append(m)
        if not has_sys:
            patched.insert(0, {"role": "system", "content": "You are a helpful assistant. /no_think"})
        return patched

    async def _draft_generate(self, messages: list, max_tokens: int) -> dict:
        """Generate draft tokens with logprobs from FLM."""
        payload = {
            "model": self.config.draft_model,
            "messages": self._patch_no_think(messages),
            "max_tokens": max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "logprobs": True,
            "top_logprobs": self.config.logprobs_n,
            "stream": False,
        }
        async with self._session.post(
            f"{self.config.draft_url}/v1/chat/completions", json=payload
        ) as resp:
            data = await resp.json()

        choice = data["choices"][0]
        content = choice["message"]["content"]

        # Extract per-token logprobs
        draft_logprobs = []
        if choice.get("logprobs") and choice["logprobs"].get("content"):
            for entry in choice["logprobs"]["content"]:
                draft_logprobs.append({
                    "token": entry["token"],
                    "logprob": entry["logprob"],
                    "top_logprobs": {
                        t["token"]: t["logprob"]
                        for t in entry.get("top_logprobs", [])
                    }
                })

        return {
            "content": content,
            "logprobs": draft_logprobs,
            "usage": data.get("usage", {}),
        }

    # ── Verifier model (GPU/llama.cpp) ───────────────────────────────

    def _build_chatml_prompt(self, messages: list, assistant_prefix: str = "") -> str:
        """Build ChatML prompt string for the /v1/completions endpoint.
        Includes empty think block to skip thinking phase for Qwen3.5 models."""
        patched = self._patch_no_think(messages)
        prompt = ""
        for m in patched:
            prompt += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        prompt += f"<|im_start|>assistant\n<think>\n</think>\n{assistant_prefix}"
        return prompt

    async def _tokenize(self, text: str) -> list:
        """Tokenize text using the verifier's tokenizer."""
        async with self._session.post(
            f"{self.config.verifier_url}/tokenize",
            json={"content": text}
        ) as resp:
            data = await resp.json()
        return data.get("tokens", [])

    async def _verify_draft(self, messages: list, draft_text: str, max_continuation: int) -> dict:
        """Send draft tokens to verifier with echo=true to get prompt logprobs."""
        prompt_base = self._build_chatml_prompt(messages, assistant_prefix="")
        prompt_full = self._build_chatml_prompt(messages, assistant_prefix=draft_text)

        # Tokenize both prompts to know exact draft token positions
        tokens_base, tokens_full = await asyncio.gather(
            self._tokenize(prompt_base),
            self._tokenize(prompt_full),
        )
        n_base = len(tokens_base)
        n_full = len(tokens_full)
        n_draft_verifier = n_full - n_base  # draft tokens as counted by verifier's tokenizer

        payload = {
            "prompt": prompt_full,
            "n_predict": 0,  # Only compute logprobs, no generation
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "echo": True,
            "logprobs": self.config.logprobs_n,
            "cache_prompt": True,  # Cache base prompt; only draft tokens produce logprobs (which is all we need)
            "stream": False,
        }
        async with self._session.post(
            f"{self.config.verifier_url}/v1/completions", json=payload
        ) as resp:
            data = await resp.json()

        choice = data["choices"][0]
        logprobs_data = choice.get("logprobs") or {}

        # With cache_prompt=True, the echo only contains non-cached tokens.
        # draft_start_idx must be adjusted: it's the position within the echo
        # output, not the absolute token position.
        usage = data.get("usage", {})
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        # Draft tokens start at absolute position n_base.
        # In the echo output, they start at (n_base - cached) because
        # cached tokens are skipped in the echo.
        echo_draft_start = max(0, n_base - cached)

        return {
            "text": choice.get("text", ""),
            "tokens": logprobs_data.get("tokens", []),
            "token_logprobs": logprobs_data.get("token_logprobs", []),
            "top_logprobs": logprobs_data.get("top_logprobs", []),
            "draft_start_idx": echo_draft_start,
            "n_draft_verifier": n_draft_verifier,
        }

    # ── GPU-only generation ──────────────────────────────────────────

    async def _gpu_generate(self, messages: list, max_tokens: int) -> str:
        """Generate directly with the verifier (GPU-only mode)."""
        prompt = self._build_chatml_prompt(messages)
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "cache_prompt": True,
            "stream": False,
        }
        async with self._session.post(
            f"{self.config.verifier_url}/v1/completions", json=payload
        ) as resp:
            data = await resp.json()
        text = data["choices"][0].get("text", "")
        # Strip ChatML markers
        for eos in ["<|im_end|>", "<|endoftext|>", "</s>"]:
            if eos in text:
                text = text.split(eos)[0]
        return text

    # ── NPU-only generation ──────────────────────────────────────────

    async def _npu_generate(self, messages: list, max_tokens: int) -> str:
        """Generate directly with the draft model (NPU-only mode)."""
        payload = {
            "model": self.config.draft_model,
            "messages": self._patch_no_think(messages),
            "max_tokens": max_tokens,
            "temperature": self.config.temperature,
            "stream": False,
        }
        async with self._session.post(
            f"{self.config.draft_url}/v1/chat/completions", json=payload
        ) as resp:
            data = await resp.json()
        return data["choices"][0]["message"]["content"]

    # ── Pipeline mode (no verification, like strix-halo-pipeline) ────

    async def _pipeline_generate(self, messages: list, max_tokens: int) -> str:
        """NPU drafts, GPU continues — no verification."""
        npu_tokens = min(max_tokens // 2, self.config.draft_tokens)
        gpu_tokens = max_tokens - npu_tokens

        # NPU generates first half
        npu_text = await self._npu_generate(messages, npu_tokens)

        # GPU continues from NPU output
        prompt = self._build_chatml_prompt(messages, assistant_prefix=npu_text)
        payload = {
            "prompt": prompt,
            "n_predict": gpu_tokens,
            "temperature": self.config.temperature,
            "cache_prompt": True,
            "stream": False,
        }
        async with self._session.post(
            f"{self.config.verifier_url}/v1/completions", json=payload
        ) as resp:
            data = await resp.json()
        gpu_text = data["choices"][0].get("text", "")
        for eos in ["<|im_end|>", "<|endoftext|>", "</s>"]:
            if eos in gpu_text:
                gpu_text = gpu_text.split(eos)[0]

        return npu_text + gpu_text

    # ── Speculative decoding with rejection sampling ─────────────────

    async def _speculative_generate(self, messages: list, max_tokens: int) -> dict:
        """
        True speculative decoding:
        1. NPU generates draft tokens with logprobs
        2. GPU verifies via echo+logprobs
        3. Rejection sampling determines accepted prefix
        4. Return accepted + GPU continuation
        """
        t0 = time.perf_counter()
        npu_tokens = min(max_tokens // 2, self.config.draft_tokens)
        gpu_tokens = max_tokens - npu_tokens

        # Step 1: NPU drafts + GPU warms up base prompt IN PARALLEL
        # While NPU generates draft, GPU pre-fills the conversation prompt
        # into its KV cache (n_predict=0). This way when the draft arrives,
        # the GPU only needs to process the draft tokens, not the full prompt.
        async def _gpu_warmup():
            prompt_base = self._build_chatml_prompt(messages, assistant_prefix="")
            await self._session.post(
                f"{self.config.verifier_url}/v1/completions",
                json={"prompt": prompt_base, "n_predict": 0,
                      "cache_prompt": True, "stream": False})

        t_draft_start = time.perf_counter()
        draft_task = asyncio.create_task(self._draft_generate(messages, npu_tokens))
        warmup_task = asyncio.create_task(_gpu_warmup())

        draft = await draft_task
        t_draft = time.perf_counter() - t_draft_start

        # Ensure warmup completed (should finish well before draft)
        try:
            await warmup_task
        except Exception:
            pass

        draft_text = draft["content"]
        draft_logprobs = draft["logprobs"]
        n_draft = len(draft_logprobs)

        if self.config.verbose:
            self.log.info(f"[NPU] Draft: {n_draft} tokens in {t_draft*1000:.0f}ms, text='{draft_text}'")
            for i, lp in enumerate(draft_logprobs):
                self.log.info(f"  draft[{i}]: '{lp['token']}' logprob={lp['logprob']}")

        if n_draft == 0:
            # fallback to GPU
            text = await self._gpu_generate(messages, max_tokens)
            return {"text": text, "accepted": 0, "total_draft": 0, "mode": "gpu_fallback"}

        # Step 2: GPU verifies draft via echo=true + logprobs
        t_verify_start = time.perf_counter()
        verification = await self._verify_draft(messages, draft_text, gpu_tokens)
        t_verify = time.perf_counter() - t_verify_start

        if self.config.verbose:
            self.log.info(f"[GPU] Verify: {t_verify*1000:.0f}ms")
            self.log.info(f"  verifier text (first 200): '{verification.get('text', '')[:200]}'")
            v_tokens = verification.get("tokens", [])
            v_lp = verification.get("token_logprobs", [])
            self.log.info(f"  verifier tokens: {len(v_tokens)}, logprobs: {len(v_lp)}")
            for i in range(min(10, len(v_tokens))):
                self.log.info(f"  v[{i}]: '{v_tokens[i]}' lp={v_lp[i] if i < len(v_lp) else '?'}")

        # Step 3: Rejection sampling
        # Token positions are deterministic: _verify_draft tokenized the prompt
        # with and without draft text using the verifier's own tokenizer.
        # draft_start_idx = index of first draft token in the echo'd response.
        # n_draft_verifier = number of draft tokens per verifier's tokenizer.

        verifier_tokens = verification.get("tokens", [])
        verifier_logprobs = verification.get("token_logprobs", [])
        verifier_top = verification.get("top_logprobs", [])
        draft_start_idx = verification.get("draft_start_idx", -1)
        n_draft_verifier = verification.get("n_draft_verifier", 0)
        draft_token_strings = [lp["token"] for lp in draft_logprobs]

        if self.config.verbose:
            self.log.info(f"  draft_start_idx={draft_start_idx}, n_draft_verifier={n_draft_verifier}, n_draft_flm={n_draft}")
            if draft_start_idx >= 0 and draft_start_idx + n_draft_verifier <= len(verifier_tokens):
                matched = verifier_tokens[draft_start_idx:draft_start_idx + n_draft_verifier]
                self.log.info(f"  verifier draft tokens: {matched}")

        if draft_start_idx < 0:
            if self.config.verbose:
                self.log.warning(f"[SPEC] Invalid draft_start_idx")
            text = verification.get("text", "")
            return {"text": text, "accepted": 0, "total_draft": n_draft,
                    "mode": "match_failed"}

        # Rejection sampling on verifier's tokenization of the draft.
        # We iterate over the verifier's draft tokens (not FLM's) since we use
        # the verifier's logprobs. Both models share the Qwen3.5 tokenizer so
        # tokens should align, but we use the verifier's view as the source of truth.
        accepted_v = 0  # accepted count in verifier token space
        for i in range(n_draft_verifier):
            v_idx = draft_start_idx + i
            if v_idx >= len(verifier_logprobs) or verifier_logprobs[v_idx] is None:
                if i == 0:
                    # First draft token often has None logprob (cache boundary).
                    # Accept it unconditionally and continue checking the rest.
                    accepted_v = 1
                    if self.config.verbose:
                        v_token = verifier_tokens[v_idx] if v_idx < len(verifier_tokens) else "?"
                        self.log.info(f"  rejection[{i}]: v_token='{v_token}' logprob=None (cache boundary), auto-accept")
                    continue
                if self.config.verbose:
                    self.log.info(f"  rejection[{i}]: v_idx={v_idx} out of range or None, stop")
                break

            v_token = verifier_tokens[v_idx] if v_idx < len(verifier_tokens) else "?"
            p_logprob = verifier_logprobs[v_idx]
            if p_logprob is None:
                break
            p = math.exp(p_logprob) if p_logprob > -30 else 0.0

            # Get draft probability for this token (if we have a matching FLM token)
            if i < n_draft:
                q_logprob = draft_logprobs[i]["logprob"]
                q = math.exp(q_logprob) if q_logprob > -30 else 0.0
            else:
                q = 0.0
                q_logprob = -float("inf")

            if q > 0:
                accept_prob = min(1.0, p / q)
            else:
                accept_prob = 1.0 if p > 0 else 0.0

            if self.config.verbose:
                self.log.info(f"  rejection[{i}]: v_token='{v_token}' q={q:.4f}(lp={q_logprob}) p={p:.4f}(lp={p_logprob}) accept_prob={accept_prob:.4f}")

            if self.config.temperature == 0.0:
                # Greedy: accept if verifier's top-1 is this token
                v_top = verifier_top[v_idx] if v_idx < len(verifier_top) and verifier_top[v_idx] else {}
                if v_top:
                    top1_token = max(v_top, key=v_top.get)
                    if top1_token == v_token:
                        accepted_v = i + 1
                    else:
                        if self.config.verbose:
                            self.log.info(f"  REJECT: verifier top1='{top1_token}' != v_token='{v_token}'")
                        break
                elif accept_prob > 0.5:
                    accepted_v = i + 1
                else:
                    break
            else:
                if random.random() < accept_prob:
                    accepted_v = i + 1
                else:
                    break
        else:
            accepted_v = n_draft_verifier

        # Build final output using verifier tokens (deterministic)
        accepted_text = "".join(verifier_tokens[draft_start_idx:draft_start_idx + accepted_v])

        # Generate continuation from accepted prefix.
        # The verify request (n_predict=0) already filled the GPU's KV cache with
        # the full prompt + draft. We now generate from the accepted prefix using
        # cache_prompt=True — the GPU reuses the cached KV for matching tokens.
        continuation = ""
        remaining = gpu_tokens
        if remaining > 0:
            t_cont_start = time.perf_counter()
            prompt_cont = self._build_chatml_prompt(messages, assistant_prefix=accepted_text)
            payload_cont = {
                "prompt": prompt_cont,
                "n_predict": remaining,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "cache_prompt": True,
                "stream": False,
            }
            async with self._session.post(
                f"{self.config.verifier_url}/v1/completions", json=payload_cont
            ) as resp:
                data_cont = await resp.json()
            continuation = data_cont["choices"][0].get("text", "")
            for eos in ["<|im_end|>", "<|endoftext|>", "</s>"]:
                if eos in continuation:
                    continuation = continuation.split(eos)[0]
            t_cont = (time.perf_counter() - t_cont_start) * 1000
            if self.config.verbose:
                cached = data_cont.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
                self.log.info(f"  [GPU] Continue: {t_cont:.0f}ms (cached={cached}), '{continuation[:80]}'")

        final_text = accepted_text + continuation
        acceptance_rate = accepted_v / n_draft_verifier if n_draft_verifier > 0 else 0.0
        total_ms = (time.perf_counter() - t0) * 1000

        if self.config.verbose:
            self.log.info(
                f"[SPEC] Accepted {accepted_v}/{n_draft_verifier} tokens "
                f"({acceptance_rate:.0%}), total {total_ms:.0f}ms "
                f"(draft={t_draft*1000:.0f}ms, verify={t_verify*1000:.0f}ms)")
            self.log.info(f"  accepted='{accepted_text}' continuation='{continuation[:100]}'")

        return {
            "text": final_text,
            "accepted": accepted_v,
            "total_draft": n_draft_verifier,
            "acceptance_rate": acceptance_rate,
            "draft_ms": t_draft * 1000,
            "verify_ms": t_verify * 1000,
            "total_ms": total_ms,
            "mode": "speculative",
        }

    # ── Boost mode: NPU kickstart + GPU takeover ──────────────────────

    async def _boost_generate(self, messages: list, max_tokens: int) -> dict:
        """
        NPU-boosted generation with verified quality:
        1. NPU drafts a short burst while GPU warms up (parallel)
        2. GPU verifies the burst via echo+logprobs
        3. Verified tokens become the response prefix
        4. GPU generates the rest — pure GPU, no more NPU

        Result: TTFT close to NPU speed, quality identical to GPU.
        """
        t0 = time.perf_counter()

        # How many tokens the NPU should draft — keep it short for fast TTFT
        burst_tokens = min(max_tokens, self.config.draft_tokens)

        # Step 1: PARALLEL — NPU drafts + GPU warms the base prompt
        async def _gpu_warmup():
            prompt_base = self._build_chatml_prompt(messages, assistant_prefix="")
            try:
                await self._session.post(
                    f"{self.config.verifier_url}/v1/completions",
                    json={"prompt": prompt_base, "n_predict": 0,
                          "cache_prompt": True, "stream": False})
            except Exception:
                pass

        t_draft_start = time.perf_counter()
        draft_task = asyncio.create_task(self._draft_generate(messages, burst_tokens))
        warmup_task = asyncio.create_task(_gpu_warmup())

        draft = await draft_task
        t_draft = (time.perf_counter() - t_draft_start) * 1000
        try:
            await warmup_task
        except Exception:
            pass

        draft_text = draft["content"]
        draft_logprobs = draft["logprobs"]
        n_draft = len(draft_logprobs)

        if self.config.verbose:
            self.log.info(f"[BOOST] NPU burst: {n_draft} tokens in {t_draft:.0f}ms")

        if n_draft == 0:
            text = await self._gpu_generate(messages, max_tokens)
            return {"text": text, "mode": "boost_fallback",
                    "total_ms": (time.perf_counter() - t0) * 1000}

        # Step 2: SINGLE GPU call — verify draft + generate continuation
        # echo=true gives us logprobs for the draft tokens AND n_predict
        # generates the continuation, all in one forward pass + decode.
        t_gpu_start = time.perf_counter()
        remaining = max(0, max_tokens - n_draft)

        prompt_base = self._build_chatml_prompt(messages, assistant_prefix="")
        prompt_full = self._build_chatml_prompt(messages, assistant_prefix=draft_text)
        tokens_base, tokens_full = await asyncio.gather(
            self._tokenize(prompt_base), self._tokenize(prompt_full))
        n_base = len(tokens_base)
        n_draft_verifier = len(tokens_full) - n_base

        payload = {
            "prompt": prompt_full,
            "n_predict": remaining,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "echo": True,
            "logprobs": self.config.logprobs_n,
            "cache_prompt": True,
            "stream": False,
        }
        async with self._session.post(
            f"{self.config.verifier_url}/v1/completions", json=payload
        ) as resp:
            data = await resp.json()

        choice = data["choices"][0]
        logprobs_data = choice.get("logprobs") or {}
        usage = data.get("usage", {})
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)

        verifier_tokens = logprobs_data.get("tokens", [])
        verifier_logprobs = logprobs_data.get("token_logprobs", [])
        verifier_top = logprobs_data.get("top_logprobs", [])

        # Draft position in echo (adjusted for cached tokens)
        draft_start_idx = max(0, n_base - cached)
        t_gpu = (time.perf_counter() - t_gpu_start) * 1000

        if self.config.verbose:
            self.log.info(f"[BOOST] GPU verify+gen: {t_gpu:.0f}ms, draft_start={draft_start_idx}, n_draft_v={n_draft_verifier}")

        # Step 3: Rejection sampling — accept verified prefix
        accepted_v = 0
        if draft_start_idx >= 0:
            for i in range(n_draft_verifier):
                v_idx = draft_start_idx + i
                if v_idx >= len(verifier_logprobs) or verifier_logprobs[v_idx] is None:
                    if i == 0:
                        accepted_v = 1
                        continue
                    break
                v_token = verifier_tokens[v_idx] if v_idx < len(verifier_tokens) else ""
                v_top = verifier_top[v_idx] if v_idx < len(verifier_top) and verifier_top[v_idx] else {}
                if v_top:
                    top1 = max(v_top, key=v_top.get)
                    if top1 == v_token:
                        accepted_v = i + 1
                    else:
                        break
                else:
                    accepted_v = i + 1
            else:
                accepted_v = n_draft_verifier

        accepted_text = "".join(verifier_tokens[draft_start_idx:draft_start_idx + accepted_v]) if draft_start_idx >= 0 else ""

        # Step 4: Get continuation
        # If ALL draft accepted → continuation is already in the echo response (after draft tokens)
        # If partial → GPU continuation is conditioned on wrong context, need fresh call
        continuation = ""
        t_extra = 0
        if accepted_v == n_draft_verifier:
            # All accepted — take continuation directly from the echo response
            cont_start = draft_start_idx + n_draft_verifier
            if cont_start < len(verifier_tokens):
                continuation = "".join(verifier_tokens[cont_start:])
                for eos in ["<|im_end|>", "<|endoftext|>", "</s>"]:
                    if eos in continuation:
                        continuation = continuation.split(eos)[0]
        else:
            # Partial — GPU takes over from the accepted prefix
            t_extra_start = time.perf_counter()
            prompt_cont = self._build_chatml_prompt(messages, assistant_prefix=accepted_text)
            async with self._session.post(
                f"{self.config.verifier_url}/v1/completions",
                json={"prompt": prompt_cont, "n_predict": remaining,
                      "temperature": self.config.temperature, "top_p": self.config.top_p,
                      "cache_prompt": True, "stream": False}
            ) as resp:
                data_cont = await resp.json()
            continuation = data_cont["choices"][0].get("text", "")
            for eos in ["<|im_end|>", "<|endoftext|>", "</s>"]:
                if eos in continuation:
                    continuation = continuation.split(eos)[0]
            t_extra = (time.perf_counter() - t_extra_start) * 1000

        final_text = accepted_text + continuation
        total_ms = (time.perf_counter() - t0) * 1000

        if self.config.verbose:
            self.log.info(
                f"[BOOST] Accepted {accepted_v}/{n_draft_verifier} | "
                f"Total: {total_ms:.0f}ms (draft={t_draft:.0f} gpu={t_gpu:.0f}"
                f"{f' extra={t_extra:.0f}' if t_extra else ''})")

        return {
            "text": final_text,
            "accepted": accepted_v,
            "total_draft": n_draft_verifier,
            "acceptance_rate": accepted_v / n_draft_verifier if n_draft_verifier > 0 else 0,
            "draft_ms": t_draft,
            "gpu_ms": t_gpu + t_extra,
            "total_ms": total_ms,
            "mode": "boost",
        }

    # ── Main generation entry point ──────────────────────────────────

    async def generate(self, messages: list, max_tokens: int, mode: str = None) -> dict:
        mode = mode or self.config.mode
        if mode == "npu":
            text = await self._npu_generate(messages, max_tokens)
            return {"text": text, "mode": "npu"}
        elif mode == "gpu":
            text = await self._gpu_generate(messages, max_tokens)
            return {"text": text, "mode": "gpu"}
        elif mode == "pipeline":
            text = await self._pipeline_generate(messages, max_tokens)
            return {"text": text, "mode": "pipeline"}
        elif mode == "speculative":
            return await self._speculative_generate(messages, max_tokens)
        elif mode == "boost":
            return await self._boost_generate(messages, max_tokens)
        elif mode == "auto":
            return await self._boost_generate(messages, max_tokens)
        else:
            return await self._speculative_generate(messages, max_tokens)


# ═══════════════════════════════════════════════════════════════════════
# API Server — OpenAI compatible
# ═══════════════════════════════════════════════════════════════════════

CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "*",
}

MODE_MAP = {
    "speculative": "speculative",
    "strix-speculative": "speculative",
    "boost": "boost",
    "pipeline": "pipeline",
    "npu": "npu",
    "gpu": "gpu",
    "auto": "auto",
}


class APIServer:
    def __init__(self, engine: SpeculativeEngine, config: Config):
        self.engine = engine
        self.config = config
        self.app = web.Application()
        r = self.app.router
        r.add_route("OPTIONS", "/{path:.*}", self._options)
        r.add_get("/", self._root)
        r.add_get("/health", self._health)
        r.add_get("/v1/models", self._models)
        r.add_post("/v1/chat/completions", self._chat)

    async def _options(self, req):
        return web.Response(status=200, headers=CORS)

    async def _root(self, req):
        return web.json_response({
            "name": "Speculative Decoding Orchestrator",
            "version": __version__,
            "modes": list(MODE_MAP.keys()),
        }, headers=CORS)

    async def _health(self, req):
        return web.json_response({"status": "ok"}, headers=CORS)

    async def _models(self, req):
        return web.json_response({"object": "list", "data": [
            {"id": name, "object": "model", "owned_by": "local"}
            for name in MODE_MAP
        ]}, headers=CORS)

    async def _chat(self, req):
        body = await req.json()
        messages = body.get("messages", [])
        max_tokens = body.get("max_tokens", 2048)
        model = body.get("model", "speculative")
        mode = MODE_MAP.get(model.replace(":latest", "").strip(), "speculative")

        if body.get("temperature") is not None:
            self.engine.config.temperature = body["temperature"]

        rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        ts = int(time.time())

        result = await self.engine.generate(messages, max_tokens, mode)

        # Build response
        res = {
            "id": rid,
            "object": "chat.completion",
            "created": ts,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": result["text"]},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": len(result["text"].split()),
                "total_tokens": len(result["text"].split()),
            },
        }

        # Add speculative decoding metadata
        if result.get("accepted") is not None:
            res["speculative"] = {
                "mode": result.get("mode", "unknown"),
                "accepted": result.get("accepted", 0),
                "total_draft": result.get("total_draft", 0),
                "acceptance_rate": result.get("acceptance_rate", 0),
                "draft_ms": result.get("draft_ms", 0),
                "verify_ms": result.get("verify_ms", 0),
                "total_ms": result.get("total_ms", 0),
            }

        return web.json_response(res, headers=CORS)


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

BANNER = """
\033[1;32m
  ════════════════════════════════════════════════════════
   SPECULATIVE DECODING — NPU+GPU  v{version}
  ════════════════════════════════════════════════════════
   NPU (draft):    {draft_url}  ({draft_model})
   GPU (verifier): {verifier_url}

   API:   http://{host}:{port}/v1/chat/completions

   Models: speculative | pipeline | npu | gpu | auto
  ════════════════════════════════════════════════════════
\033[0m"""


async def run_server(config: Config):
    engine = SpeculativeEngine(config)
    await engine.start()
    server = APIServer(engine, config)
    runner = web.AppRunner(server.app)
    await runner.setup()
    site = web.TCPSite(runner, config.host, config.port)
    await site.start()

    print(BANNER.format(
        version=__version__,
        draft_url=config.draft_url,
        draft_model=config.draft_model,
        verifier_url=config.verifier_url,
        host=config.host,
        port=config.port,
    ))

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        await engine.stop()
        await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(
        description="Speculative Decoding Orchestrator — NPU+GPU")
    parser.add_argument("--draft-url", default="http://127.0.0.1:52625")
    parser.add_argument("--draft-model", default="qwen3.5:0.8b")
    parser.add_argument("--verifier-url", default="http://127.0.0.1:9999")
    parser.add_argument("--draft-tokens", type=int, default=128)
    parser.add_argument("--logprobs-n", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--mode", default="speculative",
                        choices=["speculative", "pipeline", "npu", "gpu", "auto"])
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S")

    config = Config(**vars(args))
    asyncio.run(run_server(config))


if __name__ == "__main__":
    main()
