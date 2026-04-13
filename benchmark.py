#!/usr/bin/env python3
"""Benchmark: compare speculative/pipeline/npu/gpu modes."""
import asyncio, json, sys, time
sys.path.insert(0, ".")
from speculative_orchestrator import SpeculativeEngine, Config
import logging
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Explain quantum computing in 2 sentences.",
    "Name 3 primary colors.",
    "What is 15 * 23?",
    "Write a haiku about the ocean.",
    "Who wrote Romeo and Juliet?",
    "What is the speed of light in km/s?",
    "Explain photosynthesis in one sentence.",
]

async def main():
    flm_ip = sys.argv[1] if len(sys.argv) > 1 else "172.20.0.2"
    cfg = Config(
        draft_url=f"http://{flm_ip}:8082",
        draft_model="qwen3.5:0.8b",
        verifier_url="http://127.0.0.1:9999",
        verbose=False,
        draft_tokens=64,
    )
    engine = SpeculativeEngine(cfg)
    await engine.start()

    modes = ["gpu", "npu", "pipeline", "speculative", "boost"]
    results = {m: [] for m in modes}

    for mode in modes:
        print(f"\n{'='*70}")
        print(f"  MODE: {mode.upper()}")
        print(f"{'='*70}")
        for prompt in PROMPTS:
            t0 = time.perf_counter()
            try:
                r = await engine.generate(
                    [{"role": "user", "content": prompt}],
                    max_tokens=80, mode=mode,
                )
            except Exception as e:
                r = {"text": f"[ERROR: {e}]", "mode": mode}
            elapsed = (time.perf_counter() - t0) * 1000
            text = r.get("text", "")[:120]
            n_words = len(text.split())

            info = {
                "prompt": prompt[:50],
                "elapsed_ms": elapsed,
                "n_words": n_words,
                "text": text,
            }
            if mode == "speculative":
                info["accepted"] = r.get("accepted", 0)
                info["total_draft"] = r.get("total_draft", 0)
                info["acceptance_rate"] = r.get("acceptance_rate", 0)
                info["draft_ms"] = r.get("draft_ms", 0)
                info["verify_ms"] = r.get("verify_ms", 0)

            results[mode].append(info)
            extra = ""
            if mode == "speculative":
                extra = f" acc={info['accepted']}/{info['total_draft']} ({info['acceptance_rate']:.0%})"
            print(f"  {elapsed:7.0f}ms | {n_words:3d} words{extra} | {text[:80]}")

    # Summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"{'Mode':<14} {'Avg ms':>8} {'Avg words':>10} {'Avg accept':>12}")
    print(f"{'-'*46}")
    for mode in modes:
        avg_ms = sum(r["elapsed_ms"] for r in results[mode]) / len(results[mode])
        avg_words = sum(r["n_words"] for r in results[mode]) / len(results[mode])
        if mode == "speculative":
            avg_acc = sum(r.get("acceptance_rate", 0) for r in results[mode]) / len(results[mode])
            print(f"{mode:<14} {avg_ms:8.0f} {avg_words:10.1f} {avg_acc:11.0%}")
        else:
            print(f"{mode:<14} {avg_ms:8.0f} {avg_words:10.1f} {'N/A':>12}")

    await engine.stop()
    print("\nDone.")

asyncio.run(main())
