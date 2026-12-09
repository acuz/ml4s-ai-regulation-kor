from pathlib import Path
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
CHUNKS_DIR = DATA_DIR / 'chunks'
EMBEDDINGS_DIR = DATA_DIR / 'embeddings'
QUERIES_DIR = DATA_DIR / 'queries'
PREDICTIONS_DIR = DATA_DIR / 'predictions'
RETRIEVAL_DIR = DATA_DIR / 'retrieval'
ITERATIVE_DIR = RETRIEVAL_DIR.parent / 'iterative'

MODELS_DIR = PROJECT_ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 7555


def get_device() -> str:
    """Select the best available device."""

    if torch.cuda.is_available():
        return 'cuda'

    if torch.backends.mps.is_available():
        return 'mps'

    return 'cpu'