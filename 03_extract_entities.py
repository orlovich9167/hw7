"""Run IE inference across all model variants, measure performance."""
import json
import re
import sys
import time
import psutil
from llama_cpp import Llama
from tqdm import tqdm
from config import (
    MODELS, MODELS_DIR, DATA_DIR, RESULTS_DIR, ENTITY_TYPES,
    DEFAULT_N_CTX, DEFAULT_N_THREADS, DEFAULT_N_GPU_LAYERS,
    DEFAULT_N_BATCH, DEFAULT_TEMPERATURE, DEFAULT_MAX_TOKENS,
)


def load_model(model_path: str, n_ctx=DEFAULT_N_CTX, n_threads=DEFAULT_N_THREADS,
               n_gpu_layers=DEFAULT_N_GPU_LAYERS, n_batch=DEFAULT_N_BATCH) -> Llama:
    """Load a GGUF model."""
    print(f"Loading model: {model_path}")
    return Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_gpu_layers=n_gpu_layers,
        n_batch=n_batch,
        verbose=False,
    )


def parse_entities(text: str) -> dict:
    """Parse JSON entities from model output, fallback to regex."""
    # Try JSON parse
    try:
        match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            result = {}
            for key in ENTITY_TYPES:
                val = parsed.get(key, [])
                result[key] = val if isinstance(val, list) else [val] if val else []
            return result
    except (json.JSONDecodeError, AttributeError):
        pass

    # Fallback: regex extraction
    result = {key: [] for key in ENTITY_TYPES}
    for key in ENTITY_TYPES:
        pattern = rf'"{key}"\s*:\s*\[(.*?)\]'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            items = re.findall(r'"([^"]*)"', match.group(1))
            result[key] = items
    return result


def run_inference(model: Llama, prompt: str) -> tuple[dict, dict]:
    """Run inference and return (entities, metrics)."""
    start = time.perf_counter()
    output = model(
        prompt,
        max_tokens=DEFAULT_MAX_TOKENS,
        temperature=DEFAULT_TEMPERATURE,
        stop=["```", "\n\n\n"],
    )
    elapsed = time.perf_counter() - start

    text = output["choices"][0]["text"]
    usage = output.get("usage", {})

    entities = parse_entities(text)
    metrics = {
        "elapsed_sec": round(elapsed, 3),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "tokens_per_sec_prompt": round(usage.get("prompt_tokens", 0) / elapsed, 1) if elapsed > 0 else 0,
        "tokens_per_sec_generation": round(usage.get("completion_tokens", 0) / elapsed, 1) if elapsed > 0 else 0,
        "raw_output": text,
    }
    return entities, metrics


def process_model(model_key: str, prompts: list[dict], max_prompts: int | None = None) -> dict:
    """Process all prompts through one model variant."""
    model_info = MODELS[model_key]
    model_path = str(MODELS_DIR / model_info["filename"])

    ram_before = psutil.Process().memory_info().rss / (1024 ** 3)
    model = load_model(model_path)
    ram_after = psutil.Process().memory_info().rss / (1024 ** 3)

    subset = prompts[:max_prompts] if max_prompts else prompts
    results = []
    total_start = time.perf_counter()

    for item in tqdm(subset, desc=model_info["label"]):
        entities, metrics = run_inference(model, item["prompt"])
        results.append({
            "contract_title": item["contract_title"],
            "chunk_index": item["chunk_index"],
            "entities": entities,
            "metrics": metrics,
        })

    total_elapsed = time.perf_counter() - total_start
    del model

    return {
        "model_key": model_key,
        "label": model_info["label"],
        "num_prompts": len(subset),
        "total_time_sec": round(total_elapsed, 2),
        "ram_model_gb": round(ram_after - ram_before, 2),
        "results": results,
    }


def main():
    prompts_path = DATA_DIR / "prompts.json"
    with open(prompts_path, encoding="utf-8") as f:
        prompts = json.load(f)

    # Optional: limit prompts for testing
    max_prompts = int(sys.argv[2]) if len(sys.argv) > 2 else None
    keys = sys.argv[1:2] if len(sys.argv) > 1 and sys.argv[1] in MODELS else list(MODELS.keys())

    for model_key in keys:
        model_path = MODELS_DIR / MODELS[model_key]["filename"]
        if not model_path.exists():
            print(f"[skip] {MODELS[model_key]['label']} — model file not found")
            continue

        result = process_model(model_key, prompts, max_prompts)
        output_path = RESULTS_DIR / f"raw_{model_key}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        avg_tps = sum(r["metrics"]["tokens_per_sec_generation"] for r in result["results"]) / len(result["results"])
        print(f"\n{result['label']}: {result['total_time_sec']}s total, "
              f"{avg_tps:.1f} tok/s avg, RAM +{result['ram_model_gb']} GB")


if __name__ == "__main__":
    main()