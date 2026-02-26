"""Load CUAD dataset, extract unique contracts, chunk them, prepare prompts."""
import json
from datasets import load_dataset, VerificationMode
from config import (
    DATASET_NAME, NUM_EXAMPLES, MAX_CONTRACTS,
    CHUNK_SIZE, CHUNK_OVERLAP, DATA_DIR, PROMPT_TEMPLATE,
)


def load_cuad_contracts(num_examples: int, max_contracts: int) -> list[dict]:
    """Load CUAD PDFs and extract text from contracts."""
    print(f"Loading {DATASET_NAME}...")
    ds = load_dataset(DATASET_NAME, split="train", verification_mode=VerificationMode.NO_CHECKS)

    contracts = []
    for i, example in enumerate(ds):
        if i >= num_examples and len(contracts) >= max_contracts:
            break
        if len(contracts) >= max_contracts:
            break
        pdf = example["pdf"]
        # Extract text from all pages
        pages_text = []
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)
        full_text = "\n".join(pages_text)
        if not full_text.strip():
            continue
        # Use PDF metadata or index as title
        title = pdf.metadata.get("Title") or f"contract_{i}"
        contracts.append({
            "title": title,
            "context": full_text,
        })

    print(f"Extracted {len(contracts)} contracts from {len(ds)} PDFs")
    return contracts


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks by approximate token count (chars/4)."""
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


def prepare_prompts(contracts: list[dict]) -> list[dict]:
    """Chunk contracts and create prompts for IE."""
    prompts = []
    for contract in contracts:
        chunks = chunk_text(contract["context"], CHUNK_SIZE, CHUNK_OVERLAP)
        for i, chunk in enumerate(chunks):
            prompts.append({
                "contract_title": contract["title"],
                "chunk_index": i,
                "total_chunks": len(chunks),
                "chunk_text": chunk,
                "prompt": PROMPT_TEMPLATE.format(chunk=chunk),
            })
    return prompts


def main():
    contracts = load_cuad_contracts(NUM_EXAMPLES, MAX_CONTRACTS)
    prompts = prepare_prompts(contracts)

    output_path = DATA_DIR / "prompts.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(prompts, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(prompts)} prompts from {len(contracts)} contracts to {output_path}")
    print(f"Average chunks per contract: {len(prompts) / len(contracts):.1f}")


if __name__ == "__main__":
    main()