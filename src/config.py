from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
CHUNKS_DIR = DATA_DIR / 'chunks'
EMBEDDINGS_DIR = DATA_DIR / 'embeddings'
QUERIES_DIR = DATA_DIR / 'queries'
PREDICTIONS_DIR = DATA_DIR / 'predictions'

MODELS_DIR = PROJECT_ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 7555