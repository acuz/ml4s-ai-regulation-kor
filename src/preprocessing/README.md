# 1. Preprocessing

This is the first stage of the pipeline. It turns the raw files in `data/raw/` into one-sentence chunks with stable IDs and provenance.

The pipeline works in two steps. First it cuts each document into passages that follow its structure: one
article, recital, annex, amendment point, web-page section or abstract each. Then `--one-sentence` splits every
passage into sentences. The passage file is kept as an intermediate result: the sentences are cut from it, and it holds the full context of each sentence.

## From a source file to a sentence chunk

Example: Recital (3) of the AI Act, from `data/raw/policy/eu_ai_act_2024_1689_en.pdf`.

1. **Find the file.** `__main__.py` walks `data/raw/` in sorted order and takes a PDF as an input to `extract_pdf`.
2. **Extract.** `extraction.py` creates a document: `source`, `language`, `document_type` (from the folder: `policy` → `policy_document`) and one
   block per page. For this PDF only, `split_body_and_footnotes` separates the footnotes at the bottom of
   each page, so they do not interrupt the text.
3. **Cut into passages.** `chunking.py` splits each page into paragraphs and recognises the starts of units. It drops the header and the footer, which appear in EU acts published since 2023: the AI Act, the Digital Omnibus and the Product Liability Directive.
4. **Identify.** `chunking.py` gives also the document id and the chunk id.
5. **Clean.** `cleanup.py` normalizes language labels, drops passages under ten words or for Chinese and Japanese text, under 20 characters without whitespaces. It removes page headers that became passages of their own. Without
   `--one-sentence`, the passages are saved to `data/chunks/preprocessed_chunks.parquet` at this point.
6. **Split into sentences.** `sentences.py` splits each passage into sentence chunks. Each one keeps `page` and `section` parameters and gets its own `chunk_id`.
7. **Save.** The rows go into `data/chunks/preprocessed_sentence_chunks.parquet`.

An abstract takes a shorter path. Each record in `scholarship/scholarship_openalex.jsonl` with an abstract containing text becomes a document whose source ends in its OpenAlex ID, for example
`data/raw/scholarship/scholarship_openalex.jsonl#W4360620450`. It gives one passage, which is then split into
sentences.

## Why one-sentence chunks

We decided to use one sentence as the chunk for the pipeline. The reasons:
- **A passage often says several things; a sentence usually says one.** One vector for the whole passage mixes the topics. A vector per sentence represents one statement, so retrieval can find the provision itself, and clustering can group provisions by what they say.

- **It worked best for extracting the dimensions.** In the clustering stage, sentence embeddings gave the best results for building the regulatory dimensions.

- **Short statements are not lost.** Sentences are split after the cleanup, from passages that were kept, so a short rule inside a long article becomes a chunk of its own instead of being diluted.

## What each file does

| File | Purpose |
| --- | --- |
| `__main__.py` | Command line: find files, extract, chunk, clean, optionally split into sentences, save atomically. |
| `extraction.py` | PDF, HTML and JSONL abstracts transformed to documents with blocks. |
| `shared_data.py` | Staged EU XHTML editions and national laws (Brazil, China, Italy, Japan, Korea, Texas). |
| `chunking.py` | Blocks to units (articles, recitals, sections) to rows. The `doc_id` and `chunk_id` assignment. |
| `cleanup.py` | Language normalisation, length minimum, remove page header. |
| `sentences.py` | Sentence splitter, heading rejoin, sentence rows, and `sentence_parents` to link sentences to passages. |

## Run and inspect

```bash
python -m src.preprocessing --one-sentence
```

Install the full requirements first (`python -m pip install -e .`). Each run takes about 45 seconds and prints how many chunks the cleanup removed.

## Output description

The output file has the columns `doc_id, chunk_id, chunk_index, text, source, language, document_type, page, section`.

- `source`: the file path relative to the project root with `#record_id` for a record inside a file,
- `doc_id` is the SHA-256 of the UTF-8 source string.
- `chunk_id`: SHA-256 of the UTF-8 result of `json.dumps([doc_id, chunk_index, text], ensure_ascii=False)`.
- `chunk_index`: sentence indexes renumbered from 0 in each document.
- `page`: the number of the page where the passage starts. It's empty for HTML and JSONL sources. A sentence inherits the starting page and the section of its passage.
- `section`: article, recital, annex, amendment point, HTML heading, `Abstract`, `Footnotes`, or empty.

## Counts

| Source under `data/raw/` | Passages | Sentence chunks |
| --- | ---: | ---: |
| `conferences` | 2,808 | 19,337 |
| `scholarship` | 15,919 | 136,651 |
| `policy` | 4,964 | 23,324 |
| `shared_data_staging/eu_ai_act` | 20,947 | 119,041 |
| `shared_data_staging/national_laws` | 362 | 1,601 |
| `shared_data_staging/scholarship` | 0  | 0 |
| **Total** | **45,000** | **299,954** |

The file covers 18,869 documents. Of 18,910 documents read, 41 have no chunk left after cleanup, for example abstracts under ten words. Cleanup removed 7,228 short chunks, 73 journal headers and 60 report headers. We don't use `oecd_stri` data source because it contains only numerical statistics, not legal text and `shared_data_staging/scholarship` because it is identical to `scholarship`.

## Future work

There is no single general way to preprocess so many different types of documents. Each source format and each country's legal layout needed its own rules, so there is a room for future work on more general methods, such as trained multilingular sentence splitting, that would need fewer specific rules.