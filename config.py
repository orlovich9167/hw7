from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Create directories
for d in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    d.mkdir(exist_ok=True)

# Models to download
MODELS = {
    "llama2-q4": {
        "repo_id": "TheBloke/Llama-2-7B-Chat-GGUF",
        "filename": "llama-2-7b-chat.Q4_K_M.gguf",
        "label": "Llama-2-7B-Chat Q4_K_M",
    },
    "llama2-q8": {
        "repo_id": "TheBloke/Llama-2-7B-Chat-GGUF",
        "filename": "llama-2-7b-chat.Q8_0.gguf",
        "label": "Llama-2-7B-Chat Q8_0",
    },
    "saiga-q4": {
        "repo_id": "IlyaGusev/saiga2_7b_gguf",
        "filename": "model-q4_K.gguf",
        "label": "Saiga-7B Q4_K_M",
    },
    "saiga-q8": {
        "repo_id": "IlyaGusev/saiga2_7b_gguf",
        "filename": "model-q8_0.gguf",
        "label": "Saiga-7B Q8_0",
    },
}

# Dataset
DATASET_NAME = "theatticusproject/cuad"
NUM_EXAMPLES = 1000
MAX_CONTRACTS = 100

# Chunking
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

# Entity types
ENTITY_TYPES = ["PERSON", "ORG", "MONEY", "DATE", "CONTRACT_TYPE", "OBLIGATION", "JURISDICTION"]
SPACY_ENTITY_TYPES = ["PERSON", "ORG", "MONEY", "DATE"]

# Prompt template
PROMPT_TEMPLATE = """Extract the following entities from the legal contract text below.
Return ONLY a JSON object with these keys:
- PERSON: list of person names
- ORG: list of organization names
- MONEY: list of monetary amounts
- DATE: list of dates
- CONTRACT_TYPE: type of contract
- OBLIGATION: list of key obligations
- JURISDICTION: governing law / jurisdiction

If an entity is not found, use an empty list [].

Contract text:
{chunk}

JSON:"""

# Inference defaults
DEFAULT_N_CTX = 4096
DEFAULT_N_THREADS = 8
DEFAULT_N_GPU_LAYERS = -1
DEFAULT_N_BATCH = 512
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 512

# Optimization parameter grid
OPTIMIZATION_PARAMS = {
    "n_threads": [4, 6, 8, 10],
    "n_gpu_layers": [0, 16, 32, -1],
    "n_batch": [128, 256, 512, 1024],
}

CHUNK_SIZE_VARIANTS = [1000, 1500, 2000]

# Evaluation
SPACY_MODEL = "en_core_web_sm"
MATCH_THRESHOLD = 0.8