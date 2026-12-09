from src.config import CHUNKS_DIR, EMBEDDINGS_DIR
from src.embeddings.config import MODEL_NAME, BATCH_SIZE, CHECKPOINT_SIZE
from src.embeddings.encoder import embed_chunks
from src.embeddings.storage import get_checkpoint_state, save_checkpoint
from pathlib import Path
from tqdm import tqdm
import pandas as pd


def generate_chunk_embeddings(model, input_path=None, checkpoint_dir=None):
    if input_path is None:
        input_path = CHUNKS_DIR / 'preprocessed_chunks.parquet'

    if checkpoint_dir is None:
        dirname = input_path.stem.removeprefix('preprocessed_')
        checkpoint_dir = EMBEDDINGS_DIR / Path(MODEL_NAME).name / dirname

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    chunks = pd.read_parquet(input_path, columns=['doc_id', 'chunk_id', 'text'])

    total_chunks = len(chunks)
    processed, checkpoint_idx = get_checkpoint_state(checkpoint_dir)
    chunks = chunks.loc[~chunks['chunk_id'].isin(processed)].reset_index(drop=True)
    print(f'Total chunks:       {total_chunks:,}')
    print(f'Already processed:  {len(processed):,}')
    print(f'Remaining chunks:   {len(chunks):,}\n')


    print(f'\nModel loaded on: {model.device}')
    print(f'Batch size: {BATCH_SIZE}')
    print(f'Checkpoint size: {CHECKPOINT_SIZE}')

    with tqdm(total=total_chunks, initial=total_chunks - len(chunks), desc='Embedding chunks', unit='chunks') as pbar:
        for start in range(0, len(chunks), CHECKPOINT_SIZE):
            batch = chunks.iloc[start:start + CHECKPOINT_SIZE]
            embeddings = embed_chunks(model=model, texts=batch['text'].tolist(), batch_size=BATCH_SIZE)

            output = batch[['doc_id', 'chunk_id']].copy()
            output['embedding'] = list(embeddings)

            checkpoint_idx = save_checkpoint(output, checkpoint_idx, checkpoint_dir) 
            pbar.update(len(batch))

        print(f'Embeddings saved to {checkpoint_dir}')