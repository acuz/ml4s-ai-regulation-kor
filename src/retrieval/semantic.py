
import numpy as np
import pandas as pd


def compute_similarity_matrix(chunk_embeddings: pd.DataFrame, query_embeddings: pd.DataFrame) -> np.ndarray:
    """Compute query-to-chunk cosine similarities."""

    E = np.stack(chunk_embeddings['embedding']).astype(np.float32)
    Q = np.stack(query_embeddings['embedding']).astype(np.float32)

    return Q @ E.T


def retrieve_top_k(chunk_embeddings: pd.DataFrame, query_embeddings: pd.DataFrame, similarity_matrix: np.ndarray, k: int) -> pd.DataFrame:
    """Retrieve the top-k most similar chunks for each query."""

    results = []

    k = min(k, len(chunk_embeddings))

    chunk_ids = chunk_embeddings['chunk_id'].to_numpy()
    query_ids = query_embeddings['query_id'].to_numpy()

    for i, query_id in enumerate(query_ids):

        scores = similarity_matrix[i]

        top_indices = np.argsort(-scores)[:k] # sort the negative scores because np.argsort sorts in ascending order by default

        results.append(pd.DataFrame({
            'query_id': query_id,
            'chunk_id': chunk_ids[top_indices],
            'similarity': scores[top_indices],
            'rank': np.arange(1, k + 1),
        }))

    return pd.concat(results, ignore_index=True)


def get_candidates(retrieval_results: pd.DataFrame, chunks: pd.DataFrame, chunk_embeddings: pd.DataFrame) -> pd.DataFrame:
    """Aggregate retrieval matches into unique candidate passages."""

    candidates = (
        retrieval_results
        .groupby('chunk_id', as_index=False)
        .agg(
            max_similarity=('similarity', 'max'),
            mean_similarity=('similarity', 'mean'),
            matched_queries=('query_id', 'nunique'),
            best_rank=('rank', 'min'),
        )
        .merge(chunks, on='chunk_id', how='left', validate='one_to_one')
        .merge(
            chunk_embeddings[['chunk_id', 'embedding']],
            on='chunk_id',
            how='left',
            validate='one_to_one',
        )
        .sort_values('max_similarity', ascending=False).reset_index(drop=True)
    )

    return candidates