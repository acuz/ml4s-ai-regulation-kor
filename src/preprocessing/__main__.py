from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from tqdm import tqdm

from src.config import CHUNKS_DIR, RAW_DATA_DIR
from src.preprocessing.chunking import COLUMNS, chunk_document
from src.preprocessing.cleanup import (
    drop_page_headers,
    drop_short_chunks,
    normalise_languages,
)
from src.preprocessing.extraction import (
    extract_html,
    extract_jsonl,
    extract_pdf,
)
from src.preprocessing.sentences import sentence_chunks
from src.preprocessing.shared_data import extract_shared, read_national_languages

STRUCTURAL_FILENAME = "preprocessed_chunks.parquet"
SENTENCE_FILENAME = "preprocessed_sentence_chunks.parquet"


def find_input_files(raw_dir):
    """Provide the same sorted row order on every run."""
    return sorted(path for path in raw_dir.rglob("*") if path.is_file())


def extract_documents(path, staging, national_languages):
    """Return the documents in one file."""
    if path.is_relative_to(staging):
        return extract_shared(path, staging, national_languages)

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return [extract_pdf(path)]
    if suffix in (".html", ".htm"):
        return [extract_html(path)]
    if suffix == ".jsonl":
        return extract_jsonl(path)

    return []


def build_chunk_table(documents):
    """Chunk every document and collect the rows."""
    rows = []

    for document in tqdm(documents, desc="Chunking", unit=" docs"):
        rows.extend(chunk_document(document))

    chunks = pd.DataFrame(rows, columns=COLUMNS)
    chunks["page"] = chunks["page"].astype("Int64")

    return chunks


def save_parquet(table, output):
    """Write to a temporary file, then move it into place, so a crash never leaves a broken file"""
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / output.name
        table.to_parquet(pending, engine="pyarrow", index=False)
        pending.replace(output)


def main(one_sentence=False, output_dir=CHUNKS_DIR):
    staging = RAW_DATA_DIR / "shared_data_staging"
    national_languages = read_national_languages(staging / "national_laws")

    documents = []

    for path in tqdm(
        find_input_files(RAW_DATA_DIR), desc="Extracting documents", unit=" files"
    ):
        documents.extend(extract_documents(path, staging, national_languages))

    chunks = build_chunk_table(documents)
    chunks = normalise_languages(chunks)
    chunks = drop_short_chunks(chunks)
    chunks = drop_page_headers(chunks)

    filename = STRUCTURAL_FILENAME

    if one_sentence:
        chunks = sentence_chunks(chunks)
        filename = SENTENCE_FILENAME

    output = Path(output_dir) / filename
    save_parquet(chunks, output)
    kept_documents = chunks["doc_id"].nunique()

    print(f"Saved {len(chunks):,} chunks from {kept_documents:,} documents to {output}")
    print(
        f"{len(documents) - kept_documents:,} of {len(documents):,} documents read had no chunk left"
    )

    return output


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Extract text from data/raw/ and save it as chunks."
    )

    parser.add_argument(
        "--one-sentence",
        action="store_true",
        help=f"Split each retained passage into sentences and write {SENTENCE_FILENAME}.",
    )

    main(one_sentence=parser.parse_args().one_sentence)
