import argparse
from pathlib import Path

from src.embeddings.config import MODEL_NAME, MAX_SEQ_LENGTH
from src.embeddings.encoder import load_model
from src.embeddings.queries import generate_query_embeddings
from src.embeddings.chunks import generate_chunk_embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--query-file', type=Path)
    parser.add_argument('--chunks-file', type=Path)
    parser.add_argument('--query-embeddings', type=Path)
    parser.add_argument('--chunk-embeddings', type=Path)
    parser.add_argument('--queries-only', action='store_true')
    args = parser.parse_args()

    model = load_model(model_name=MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH)
    generate_query_embeddings(model, input_path=args.query_file, output_path=args.query_embeddings)
    if not args.queries_only:
        generate_chunk_embeddings(model, input_path=args.chunks_file, checkpoint_dir=args.chunk_embeddings)


if __name__ == '__main__':
    main()