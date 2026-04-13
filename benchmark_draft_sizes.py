#!/usr/bin/env python3
"""Compare acceptance rates across draft model sizes."""
import asyncio, json, sys, time
sys.path.insert(0, ".")
from speculative_orchestrator import SpeculativeEngine, Config
import logging
logging.basicConfig(level=logging.WARNING)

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

async def benchmark_draft(flm_ip, model_name, verifier_url):
    """Run speculative benchmark with a given draft model."""
    # Restart FLM with new model
    import subprocess
    subprocess.run([
        "docker", "exec", "-u", "root", "flm-builder", "bash", "-c",
        f"kill -9 $(pgrep flm) 2>/dev/null; sleep 1; "
        f"export FLM_CONFIG_PATH=/opt/fastflowlm/share/flm/model_list.json; "
        f"export LD_LIBRARY_PATH=/opt/fastflowlm/lib:$LD_LIBRARY_PATH; "
        f"nohup /opt/fastflowlm/bin/flm serve {model_name} --host 0.0.0.0 --port 8082 --pmode performance > /tmp/flm.log 2>&1 &"
    ], capture_output=True)

    # Wait for FLM
    for _ in range(30):
        try:
            r = subprocess.run(
                ["docker", "exec", "flm-builder", "curl", "-s", "http://127.0.0.1:8082/v1/models"],
                capture_output=True, text=True, timeout=3)
            if "model" in r.stdout:
                break
        except Exception:
            pass
        await asyncio.sleep(1)
    else:
        print(f"  FAILED to start {model_name}")
        return None

    cfg = Config(
        draft_url=f"http://{flm_ip}:8082",
        draft_model=model_name,
        verifier_url=verifier_url,
        verbose=False, draft_tokens=64,
    )
    engine = SpeculativeEngine(cfg)
    await engine.start()

    results = []
    for prompt in PROMPTS:
        try:
            r = await engine.generate(
                [{"role": "user", "content": prompt}],
                max_tokens=80, mode="speculative",
            )
            results.append({
                "prompt": prompt[:40],
                "accepted": r.get("accepted", 0),
                "total": r.get("total_draft", 0),
                "rate": r.get("acceptance_rate", 0),
                "ms": r.get("total_ms", 0),
                "text": r.get("text", "")[:60],
            })
        except Exception as e:
            results.append({"prompt": prompt[:40], "accepted": 0, "total": 0, "rate": 0, "ms": 0, "text": f"ERROR: {e}"})

    await engine.stop()
    return results


async def main():
    flm_ip = sys.argv[1] if len(sys.argv) > 1 else "172.20.0.2"
    verifier_url = "http://127.0.0.1:9999"

    draft_models = ["qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b"]
    all_results = {}

    for model in draft_models:
        print(f"\n{'='*70}")
        print(f"  DRAFT: {model}  |  VERIFIER: Qwen3.5-35B-A3B")
        print(f"{'='*70}")

        results = await benchmark_draft(flm_ip, model, verifier_url)
        if results is None:
            continue
        all_results[model] = results

        for r in results:
            rate = f"{r['rate']:.0%}" if r['total'] > 0 else "N/A"
            print(f"  {r['ms']:5.0f}ms | {r['accepted']:2d}/{r['total']:2d} ({rate:>4s}) | {r['text']}")

    # Comparison table
    print(f"\n{'='*70}")
    print(f"  COMPARISON: Acceptance Rate by Draft Size")
    print(f"{'='*70}")
    print(f"{'Prompt':<42} {'0.8B':>6} {'2B':>6} {'4B':>6}")
    print(f"{'-'*62}")

    for i, prompt in enumerate(PROMPTS):
        row = f"{prompt[:40]:<42}"
        for model in draft_models:
            if model in all_results and i < len(all_results[model]):
                r = all_results[model][i]
                row += f" {r['rate']:5.0%}"
            else:
                row += "   N/A"
        print(row)

    print(f"{'-'*62}")
    row = f"{'AVERAGE':<42}"
    for model in draft_models:
        if model in all_results:
            avg = sum(r["rate"] for r in all_results[model]) / len(all_results[model])
            row += f" {avg:5.0%}"
        else:
            row += "   N/A"
    print(row)

    row = f"{'AVG TIME (ms)':<42}"
    for model in draft_models:
        if model in all_results:
            avg = sum(r["ms"] for r in all_results[model]) / len(all_results[model])
            row += f" {avg:5.0f}"
        else:
            row += "   N/A"
    print(row)

asyncio.run(main())
