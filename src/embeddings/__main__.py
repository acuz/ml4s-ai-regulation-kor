
from src.embeddings.config import MODEL_NAME, MAX_SEQ_LENGTH
from src.embeddings.encoder import load_model
from src.embeddings.queries import generate_query_embeddings
from src.embeddings.chunks import generate_chunk_embeddings


def main():
    model = load_model(model_name=MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH)
    generate_query_embeddings(model)
    generate_chunk_embeddings(model)


if __name__ == '__main__':
    main()
