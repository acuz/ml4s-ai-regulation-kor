
from pathlib import Path
import pandas as pd
from src.config import CHUNKS_DIR, EMBEDDINGS_DIR, RETRIEVAL_DIR, QUERIES_DIR
from src.embeddings.config import MODEL_NAME
from src.retrieval.config import TOP_K
from src.retrieval.semantic import compute_similarity_matrix, retrieve_top_k, get_candidates


def main():

    embeddings_dir = EMBEDDINGS_DIR / Path(MODEL_NAME).name
    chunks = pd.read_parquet(CHUNKS_DIR / 'preprocessed_chunks.parquet')
    chunk_embeddings = pd.read_parquet(embeddings_dir / 'chunks')
    query_embeddings = pd.read_parquet(embeddings_dir / 'queries' / 'queries.parquet')

    assert chunks['chunk_id'].is_unique
    assert chunk_embeddings['chunk_id'].is_unique
    assert query_embeddings['query_id'].is_unique
    assert set(chunks['chunk_id']) == set(chunk_embeddings['chunk_id'])

    print(f'Chunks: {len(chunk_embeddings):,}')
    print(f'Queries: {len(query_embeddings):,}')

    similarity_matrix = compute_similarity_matrix(chunk_embeddings, query_embeddings)
    print(f'Similarity matrix shape: {similarity_matrix.shape}')

    retrieval_results = retrieve_top_k(chunk_embeddings, query_embeddings, similarity_matrix, k=TOP_K)
    candidates = get_candidates(retrieval_results, chunks, chunk_embeddings)

    RETRIEVAL_DIR.mkdir(parents=True, exist_ok=True)
    retrieval_results.to_parquet(RETRIEVAL_DIR / 'retrieval_results.parquet', index=False)
    candidates.to_parquet(RETRIEVAL_DIR / 'candidates.parquet', engine='pyarrow', index=False)

    print(f'Total retrieval matches: {len(retrieval_results):,}')
    print(f'Unique candidates: {len(candidates):,}')
    print(f'Results saved to {RETRIEVAL_DIR}')


if __name__ == '__main__':
    main()
