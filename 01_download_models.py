"""Download GGUF model files from Hugging Face Hub."""
import sys
from huggingface_hub import hf_hub_download
from config import MODELS, MODELS_DIR


def download_model(model_key: str, model_info: dict) -> None:
    dest = MODELS_DIR / model_info["filename"]
    if dest.exists():
        size_gb = dest.stat().st_size / (1024 ** 3)
        print(f"[skip] {model_info['label']} already exists ({size_gb:.1f} GB)")
        return

    print(f"[download] {model_info['label']} from {model_info['repo_id']}...")
    hf_hub_download(
        repo_id=model_info["repo_id"],
        filename=model_info["filename"],
        local_dir=str(MODELS_DIR),
    )
    size_gb = dest.stat().st_size / (1024 ** 3)
    print(f"[done] {model_info['label']} ({size_gb:.1f} GB)")


def main():
    keys = sys.argv[1:] if len(sys.argv) > 1 else list(MODELS.keys())
    for key in keys:
        if key not in MODELS:
            print(f"[error] Unknown model key: {key}. Available: {list(MODELS.keys())}")
            continue
        download_model(key, MODELS[key])


if __name__ == "__main__":
    main()