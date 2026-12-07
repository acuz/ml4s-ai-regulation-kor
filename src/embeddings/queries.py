from src.config import EMBEDDINGS_DIR, QUERIES_DIR
from src.embeddings.config import BATCH_SIZE, MODEL_NAME
from src.embeddings.encoder import embed_queries
import pandas as pd
from pathlib import Path


def generate_query_embeddings(model, input_path=None, output_path=None):
    if input_path is None:
        input_path = QUERIES_DIR / 'queries.csv'

    if output_path is None:
        output_path = EMBEDDINGS_DIR / Path(MODEL_NAME).name / 'queries' / f'{input_path.stem}.parquet'

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        print('Query embeddings already exist. Skipping.')
        return

    queries = pd.read_csv(input_path)
    embeddings = embed_queries(model=model, queries=queries['query'].tolist(), batch_size=BATCH_SIZE)
    queries['embedding'] = list(embeddings)

    queries.to_parquet(output_path, engine='pyarrow', index=False)

    print(f'Saved {len(queries)} query embeddings.')