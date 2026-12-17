import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd
from src.config import QUERIES_DIR, CHUNKS_DIR, RETRIEVAL_DIR, ITERATIVE_DIR
from src.retrieval.config import TOP_K


def run(module, *args):
    subprocess.run([sys.executable, '-m', module, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--n-descriptions', type=int, default=10)
    parser.add_argument('--k', type=int, default=TOP_K)
    parser.add_argument('--chunks-file', type=Path, default=CHUNKS_DIR / 'preprocessed_chunks.parquet')

    parser.add_argument('--dimensions', type=int, default=50)
    parser.add_argument('--method', type=str, default='DBSCAN')
    parser.add_argument('--eps', type=float, default=0.17)
    parser.add_argument('--min_samples', type=int, default=5)

    args = parser.parse_args()

    if args.iterations < 0 or args.n_descriptions < 1 or args.k < 1:
        parser.error('Invalid iterations, n-queries or k')

    case = args.chunks_file.stem.removeprefix('preprocessed_')
    output_dir = ITERATIVE_DIR / case / args.method.lower()
    output_dir.mkdir(parents=True, exist_ok=True)

    queries = pd.read_csv(QUERIES_DIR / 'queries.csv')

    for i in range(args.iterations + 1):

        print(f'\n--- Iteration {i} ---')

        iteration_dir = output_dir / f'iteration_{i}'
        iteration_dir.mkdir(parents=True, exist_ok=True)

        query_file = iteration_dir / 'queries.csv'
        query_embeddings = iteration_dir / 'query_embeddings.parquet'
        clustering_dir = iteration_dir / 'clustering'
        labeling_dir = iteration_dir / 'cluster_labeling'
        candidates_file = iteration_dir / f'k_{args.k}' / 'candidates.parquet'

        queries.to_csv(query_file, index=False)

        run('src.embeddings', '--chunks-file', args.chunks_file, '--query-file', query_file, '--query-embeddings', query_embeddings, '--queries-only')
        run('src.retrieval', '--chunks-file', args.chunks_file, '--query-embeddings', query_embeddings, '--output-dir', iteration_dir, '--k', args.k)
        run('src.clustering', '--input_path', candidates_file, '--output_dir', clustering_dir, '--dimensions', args.dimensions, '--method', args.method, '--eps', args.eps, '--min_samples', args.min_samples)
        run('src.cluster_labelling', '--input_path', clustering_dir / 'labeled_chunks.parquet', '--output_dir', labeling_dir)

        if i == args.iterations:
            break

        descriptions = pd.read_csv(labeling_dir / 'cluster_descriptions.csv').dropna(subset=['label']).sort_values('chunks_per_cluster', ascending=False)
        new_queries = descriptions[['label']].rename(columns={'label': 'query'})
        new_queries = new_queries.drop_duplicates(subset='query')
        new_queries = new_queries[~new_queries['query'].isin(queries['query'])].head(args.n_descriptions)

        if new_queries.empty:
            print('No new queries. Stopping.')
            break

        new_queries['query_id'] = [f'iter_{i + 1}_{j}' for j in range(len(new_queries))]
        queries['query_id'] = queries['query_id'].astype(str)
        queries = pd.concat([queries, new_queries], ignore_index=True)

        print(f'Added {len(new_queries)} new queries.')
        print(f'Total queries: {len(queries)}')


if __name__ == '__main__':
    main()