"""Three inference optimizations: params tuning, context optimization, batching."""
import json
import time
from llama_cpp import Llama
from tqdm import tqdm
from config import (
    MODELS, MODELS_DIR, DATA_DIR, RESULTS_DIR,
    DEFAULT_N_CTX, DEFAULT_TEMPERATURE, DEFAULT_MAX_TOKENS,
    OPTIMIZATION_PARAMS, CHUNK_SIZE_VARIANTS, CHUNK_OVERLAP,
    PROMPT_TEMPLATE,
)

BENCHMARK_MODEL = "llama2-q4"
NUM_BENCHMARK_PROMPTS = 10


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks by approximate token count (chars/4).

    Inlined from 02_prepare_data.py to avoid fragile cross-module import
    (module name starts with a digit, and importing it pulls in heavy deps).
    """
    char_chunk = chunk_size * 4
    char_overlap = overlap * 4
    chunks = []
    start = 0
    while start < len(text):
        end = start + char_chunk
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += char_chunk - char_overlap
    return chunks


def load_benchmark_prompts(n: int) -> list[dict]:
    with open(DATA_DIR / "prompts.json", encoding="utf-8") as f:
        return json.load(f)[:n]


def _run_prompts(model: Llama, prompts: list[dict]) -> float:
    """Run prompts and return total elapsed time."""
    start = time.perf_counter()
    for p in prompts:
        model(p["prompt"], max_tokens=DEFAULT_MAX_TOKENS, temperature=DEFAULT_TEMPERATURE)
    return round(time.perf_counter() - start, 3)


# --- Optimization 1: Generation parameters ---

def benchmark_params(prompts: list[dict]) -> list[dict]:
    """Benchmark different n_threads / n_gpu_layers / n_batch combinations."""
    model_path = str(MODELS_DIR / MODELS[BENCHMARK_MODEL]["filename"])
    results = []

    print("\n=== Optimization 1: n_threads ===")
    for n_threads in OPTIMIZATION_PARAMS["n_threads"]:
        model = Llama(model_path=model_path, n_ctx=DEFAULT_N_CTX,
                      n_threads=n_threads, n_gpu_layers=-1, n_batch=512, verbose=False)
        elapsed = _run_prompts(model, prompts)
        results.append({"param": "n_threads", "value": n_threads, "total_sec": elapsed})
        print(f"  n_threads={n_threads}: {elapsed:.2f}s")
        del model

    print("\n=== Optimization 1: n_gpu_layers ===")
    for n_gpu_layers in OPTIMIZATION_PARAMS["n_gpu_layers"]:
        model = Llama(model_path=model_path, n_ctx=DEFAULT_N_CTX,
                      n_threads=8, n_gpu_layers=n_gpu_layers, n_batch=512, verbose=False)
        elapsed = _run_prompts(model, prompts)
        results.append({"param": "n_gpu_layers", "value": n_gpu_layers, "total_sec": elapsed})
        print(f"  n_gpu_layers={n_gpu_layers}: {elapsed:.2f}s")
        del model

    print("\n=== Optimization 1: n_batch ===")
    for n_batch in OPTIMIZATION_PARAMS["n_batch"]:
        model = Llama(model_path=model_path, n_ctx=DEFAULT_N_CTX,
                      n_threads=8, n_gpu_layers=-1, n_batch=n_batch, verbose=False)
        elapsed = _run_prompts(model, prompts)
        results.append({"param": "n_batch", "value": n_batch, "total_sec": elapsed})
        print(f"  n_batch={n_batch}: {elapsed:.2f}s")
        del model

    return results


# --- Optimization 2: Context optimization ---

FEW_SHOT_EXAMPLE = '''
Example:
Contract text: "This Agreement is entered into by John Smith and Acme Corp on January 1, 2024..."
JSON:
{"PERSON": ["John Smith"], "ORG": ["Acme Corp"], "MONEY": [], "DATE": ["January 1, 2024"], "CONTRACT_TYPE": ["Agreement"], "OBLIGATION": [], "JURISDICTION": []}
'''


def benchmark_context(prompts: list[dict]) -> list[dict]:
    """Compare zero-shot vs few-shot, different chunk sizes."""
    model_path = str(MODELS_DIR / MODELS[BENCHMARK_MODEL]["filename"])
    model = Llama(model_path=model_path, n_ctx=DEFAULT_N_CTX,
                  n_threads=8, n_gpu_layers=-1, n_batch=512, verbose=False)
    results = []

    # Zero-shot vs few-shot
    print("\n=== Optimization 2: zero-shot vs few-shot ===")
    elapsed_zero = _run_prompts(model, prompts)
    results.append({"param": "prompt_style", "value": "zero-shot", "total_sec": elapsed_zero})
    print(f"  zero-shot: {elapsed_zero:.2f}s")

    few_shot_prompts = []
    for p in prompts:
        new_prompt = PROMPT_TEMPLATE.format(chunk=p["chunk_text"])
        new_prompt = new_prompt.replace("Contract text:", FEW_SHOT_EXAMPLE + "\nContract text:")
        few_shot_prompts.append({**p, "prompt": new_prompt})

    elapsed_few = _run_prompts(model, few_shot_prompts)
    results.append({"param": "prompt_style", "value": "few-shot", "total_sec": elapsed_few})
    print(f"  few-shot: {elapsed_few:.2f}s")

    # Chunk sizes
    print("\n=== Optimization 2: chunk sizes ===")
    # Get a sample contract text from prompts
    sample_text = " ".join(p["chunk_text"] for p in prompts[:3])

    for cs in CHUNK_SIZE_VARIANTS:
        chunks = chunk_text(sample_text, cs, CHUNK_OVERLAP)
        cs_prompts = [{"prompt": PROMPT_TEMPLATE.format(chunk=c), "chunk_text": c} for c in chunks[:5]]
        elapsed = _run_prompts(model, cs_prompts)
        results.append({"param": "chunk_size", "value": cs, "total_sec": elapsed, "num_chunks": len(chunks)})
        print(f"  chunk_size={cs}: {elapsed:.2f}s ({len(chunks)} chunks)")

    del model
    return results


# --- Optimization 3: Batching ---

def benchmark_batching(prompts: list[dict]) -> list[dict]:
    """Compare model reload per prompt vs single load."""
    model_path = str(MODELS_DIR / MODELS[BENCHMARK_MODEL]["filename"])
    results = []

    # Single model load (reuse)
    print("\n=== Optimization 3: single load (reuse) ===")
    model = Llama(model_path=model_path, n_ctx=DEFAULT_N_CTX,
                  n_threads=8, n_gpu_layers=-1, n_batch=512, verbose=False)
    elapsed_reuse = _run_prompts(model, prompts)
    results.append({"param": "batching", "value": "single_load", "total_sec": elapsed_reuse})
    print(f"  single load: {elapsed_reuse:.2f}s")
    del model

    # Reload model per prompt
    print("\n=== Optimization 3: reload per prompt ===")
    start = time.perf_counter()
    for p in tqdm(prompts, desc="reload-per-prompt"):
        m = Llama(model_path=model_path, n_ctx=DEFAULT_N_CTX,
                  n_threads=8, n_gpu_layers=-1, n_batch=512, verbose=False)
        m(p["prompt"], max_tokens=DEFAULT_MAX_TOKENS, temperature=DEFAULT_TEMPERATURE)
        del m
    elapsed_reload = time.perf_counter() - start
    results.append({"param": "batching", "value": "reload_per_prompt", "total_sec": round(elapsed_reload, 3)})
    print(f"  reload per prompt: {elapsed_reload:.2f}s")

    return results


def main():
    prompts = load_benchmark_prompts(NUM_BENCHMARK_PROMPTS)
    all_results = {}

    all_results["params"] = benchmark_params(prompts)
    all_results["context"] = benchmark_context(prompts)
    all_results["batching"] = benchmark_batching(prompts)

    output_path = RESULTS_DIR / "optimization_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()