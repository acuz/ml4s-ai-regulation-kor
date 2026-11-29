
from pathlib import Path
import pandas as pd


def save_checkpoint(df: pd.DataFrame, checkpoint_idx: int, checkpoint_dir: Path) -> int:
    """Save a batch of embeddings."""

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_path = checkpoint_dir / f"batch_{checkpoint_idx:03d}.parquet"
    temp_path = output_path.with_suffix('.tmp')
    df.to_parquet(temp_path, index=False, engine='pyarrow')
    temp_path.replace(output_path)

    return checkpoint_idx + 1


def get_checkpoint_state(checkpoint_dir: Path) -> tuple[set[str], int]:
    """Recover processed chunk IDs and the next checkpoint index."""

    checkpoint_files = sorted(checkpoint_dir.glob('batch_*.parquet'))
    processed_chunks = set()
    for path in checkpoint_files:
        df = pd.read_parquet(path, columns=['chunk_id'])
        processed_chunks.update(df['chunk_id'])

    checkpoint_idx = max((int(path.stem.split('_')[-1]) for path in checkpoint_files ), default=-1) + 1

    return processed_chunks, checkpoint_idx
