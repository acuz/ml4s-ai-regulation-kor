import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.config import CHUNKS_DIR, EMBEDDINGS_DIR, RETRIEVAL_DIR
from src.embeddings.config import MODEL_NAME
from src.retrieval.config import TOP_K
from src.retrieval.semantic import compute_similarity_matrix, retrieve_top_k, get_candidates


def save_results(results: pd.DataFrame, candidates: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        results_path = Path(temp_dir) / 'retrieval_results.parquet'
        candidates_path = Path(temp_dir) / 'candidates.parquet'
        results.to_parquet(results_path, index=False, engine='pyarrow')
        candidates.to_parquet(candidates_path, index=False, engine='pyarrow')
        results_path.replace(output_dir / results_path.name)
        candidates_path.replace(output_dir / candidates_path.name)


def main():
    parser = argparse.ArgumentParser(description='Retrieve passages for one or more top-k cutoffs.')
    parser.add_argument(
        '--k', type=int, nargs='+', metavar='K',
        help=f'Positive cutoffs for a sensitivity run. Omit to run the project default (k={TOP_K}).',
    )
    args = parser.parse_args()
    if args.k is not None and min(args.k) < 1:
        parser.error('--k values must be positive integers')
    cutoffs = sorted(set(args.k)) if args.k is not None else [TOP_K]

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

    ranked_matches = retrieve_top_k(chunk_embeddings, query_embeddings, similarity_matrix, k=max(cutoffs))

    for k in cutoffs:
        results = ranked_matches.loc[ranked_matches['rank'] <= k]
        candidates = get_candidates(results, chunks, chunk_embeddings)
        output_dir = RETRIEVAL_DIR if args.k is None else RETRIEVAL_DIR / 'sensitivity' / f'k_{k}'
        save_results(results, candidates, output_dir)
        print(f'k={k}: {len(results):,} retrieval matches, {len(candidates):,} unique candidates')
        print(f'Results saved to {output_dir}')


if __name__ == '__main__':
    main()
