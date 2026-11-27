import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from typing import Optional
from ..config import MODELS_DIR

def get_device() -> str:
    """Select the best available device."""

    if torch.cuda.is_available():
        return 'cuda'

    if torch.backends.mps.is_available():
        return 'mps'

    return 'cpu'


def load_model(model_name: str, device: Optional[str]=None, max_seq_length: Optional[int]=None) -> SentenceTransformer:
    """Initialize the embedding model."""
    device = device or get_device()
    model = SentenceTransformer(model_name, device=device, cache_folder=MODELS_DIR, model_kwargs={"dtype": torch.bfloat16})

    if max_seq_length is not None:
        model.max_seq_length = max_seq_length

    return model


def embed_chunks(model: SentenceTransformer, texts: list[str], batch_size: int) -> np.ndarray:
    """Generate l2-normalized embeddings for document chunks."""

    return model.encode_document(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32, copy=False)


def embed_queries(model: SentenceTransformer, queries: list[str], batch_size: int) -> np.ndarray:
    """Generate l2-normalized query embeddings."""

    return model.encode_query(
        queries,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32, copy=False)
