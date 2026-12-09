from pathlib import Path
import pandas as pd
from src.preprocessing.chunking import chunk_document
from src.preprocessing.extraction import extract_html, extract_jsonl, extract_pdf
from tqdm import tqdm
from pathlib import Path
from src.config import RAW_DATA_DIR, CHUNKS_DIR

COLUMNS = [
    "doc_id",
    "chunk_id",
    "chunk_index",
    "text",
    "source",
    "language",
    "document_type",
    "page",
    "section",
]


def main():
    docs = []
    for path in tqdm(sorted(RAW_DATA_DIR.rglob("*")), desc="Extracting documents", unit=" files"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            docs.append(extract_pdf(path))
        elif suffix in (".html", ".htm"):
            docs.append(extract_html(path))
        elif suffix == ".jsonl":
            docs.extend(extract_jsonl(path))

    chunks = []
    for doc in tqdm(docs, desc="Chunking documents", unit=" docs"):
        chunks.extend(chunk_document(doc))

    df = pd.DataFrame(chunks, columns=COLUMNS)
    df["page"] = df["page"].astype("Int64")

    output_dir = Path(CHUNKS_DIR)
    output_dir.mkdir(exist_ok=True)
    df.to_parquet(output_dir / 'preprocessed_chunks.parquet', engine="pyarrow", index=False)
    print(f"Saved {len(df):,} chunks from {len(docs):,} documents to {output_dir}")


if __name__ == "__main__":
    main()
