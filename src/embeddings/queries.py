from src.config import EMBEDDINGS_DIR, QUERIES_DIR
from src.embeddings.config import BATCH_SIZE, MODEL_NAME
from src.embeddings.encoder import embed_queries
import pandas as pd
from pathlib import Path


def generate_query_embeddings(model):
    output_path = EMBEDDINGS_DIR / Path(MODEL_NAME).name / 'queries'
    output_path.mkdir(parents=True, exist_ok=True)
    if (output_path / 'queries.parquet').exists():
        print('Query embeddings already exist. Skipping.')
        return
    
    queries = pd.read_csv(QUERIES_DIR / 'queries.csv')
    embeddings = embed_queries(model=model, queries=queries['query'].tolist(), batch_size=BATCH_SIZE)
    queries['embedding'] = list(embeddings)

    queries.to_parquet(output_path / 'queries.parquet', engine='pyarrow', index=False)

    print(f'Saved {len(queries)} query embeddings.')