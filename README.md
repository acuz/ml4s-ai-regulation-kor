# Measuring AI regulatory stringency from legal texts

ML4Science project, CS-433 Machine Learning, EPFL, autumn 2026. Hosted by the STIP lab.

How strict is AI regulation, and how does it compare across countries? The project builds a multilingual
ML pipeline that retrieves and classifies provisions in AI regulations and turns them into a comparable
cross-country stringency index. It also asks how robust that index is, and how much it depends on modelling
and aggregation choices.

The data sources are described in [data/README.md](data/README.md).



## Installation

Run all terminal commands from the repository root. Use a Python version compatible with the project dependencies.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the project and its dependencies in editable mode:

```bash
python -m pip install -e .
```

The editable installation makes the `src` package importable from scripts and notebooks. Dependencies are read from `requirements.txt` through `pyproject.toml`.

## Usage

All commands should be executed from the repository root with the virtual environment activated.

### 1. Preprocessing

The preprocessing pipeline reads every source in `data/raw/` and splits the text into one-sentence chunks.
These are the chunks the later stages use. The sources are:
- the policy documents,
- the conference and scholarship abstracts,
- the EU AI Act in 24 languages,
- the national AI laws of Brazil, China, Italy, Japan, Korea and Texas.

Download the shared data folder (see [data/README.md](data/README.md)) and put it in `data/raw/shared_data_staging/`.

```bash
python -m src.preprocessing --one-sentence
```

**Input:** `data/raw/`

**Output:** `data/chunks/preprocessed_sentence_chunks.parquet`: 299,954 sentence chunks from 18,869 documents

The columns are `doc_id, chunk_id, chunk_index, text, source, language, document_type, page, section`. Each
sentence keeps the `source`, `page` and `section` of the article, recital or abstract it comes from. The IDs
are SHA-256 hashes of the content, so the same input always gives the same IDs.

Without `--one-sentence`, the command writes the passages that the sentences are split from to
`data/chunks/preprocessed_chunks.parquet`, one article, recital or abstract per row. The details, including why
we use sentence chunks, are in [src/preprocessing/README.md](src/preprocessing/README.md).

### 2. Embedding generation

The embedding pipeline generates multilingual embeddings for the preprocessed document chunks and a predefined set of retrieval queries using [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B).
Document chunks and queries are encoded using the same model.
All embeddings are L2-normalized and stored as 4096-dimensional vectors.

Run:

```bash
python -m src.embeddings
```

**Input:**

- `data/chunks/preprocessed_chunks.parquet`
- `data/queries/queries.csv`

**Output:**

- `data/embeddings/Qwen3-Embedding-8B/chunks/batch_*.parquet`
- `data/embeddings/Qwen3-Embedding-8B/queries/queries.parquet`

Chunk embeddings are saved in Parquet checkpoints. If generation is interrupted, rerunning the command resumes from the last saved checkpoint, skipping previously embedded chunks.

Query embeddings are stored separately and can be reused across runs, provided that the queries and embedding model configuration remain unchanged.

Model and inference parameters, including batch size and checkpoint size, are defined in `src/embeddings/config.py`.

### 3. Semantic retrieval

The retrieval pipeline identifies potentially relevant passages by computing the cosine similarity between the query and document chunk embeddings.

For each query, the top-k most similar chunks are retrieved. The retrieved passages are then deduplicated by chunk ID to create a set of candidate passages for subsequent classification.

```bash
python -m src.retrieval
```

**Input:**

- `data/chunks/preprocessed_chunks.parquet`
- `data/embeddings/Qwen3-Embedding-8B/chunks/*`
- `data/embeddings/Qwen3-Embedding-8B/queries/queries.parquet`

**Output:**

- `data/retrieval/retrieval_results.parquet`
- `data/retrieval/candidates.parquet`

The retrieval results contain the query and chunk ids, cosine similarity scores and retrieval ranks.

The candidates dataset contains unique retrieved passages, aggregated retrieval statistics and the original document metadata.

The standard run uses `TOP_K` (currently 500) from `src/retrieval/config.py`.

#### Sensitivity analysis

Pass the cutoffs you want to compare from the same embeddings:

```bash
python -m src.retrieval --k 100 250 500 1000
```

Each cutoff writes `retrieval_results.parquet` and `candidates.parquet` under `data/retrieval/sensitivity/k_<k>/`. For example, use `data/retrieval/sensitivity/k_250/candidates.parquet` as the candidate input at k=250. 

The sweep ranks each query once up to the largest requested k. For each cutoff, it keeps matches with `rank <= k` and recomputes the candidate statistics from those matches. If k exceeds the number of available chunks, that cutoff includes every chunk per query.


### 4. Chunk clustering

The clustering pipeline gathers thematically similar chunks together, based on the previously generated embeddings.

Using a chosen method (DBSCAN or HDBSCAN) and parameters (minimum number of passages in a cluster and eps), the chunks are clustered.

After running the previous part of the pipeline, user has to inspect the graphs in the `src/clustering/clustering_dimension_testing.ipynb` to pick the proper paramaters.

Then run:

```bash
python -m src.clustering --dimensions m --eps x --min_samples n 
```

**Input:**
- `data/retrieval/candidates.parquet`


**Output:**

- `data/clustering/labeled_chunks.parquet`

### 5. Cluster labeling

The cluster labeling pipeline labels each cluster to describe the theme which is prevalent in the chunks.

Run:

```bash
python -m src.cluster_labeling
```

**Input:**
- `data/clustering/labeled_chunks.parquet`


**Output:**

- `data/cluster_labeling/cluster_descriptions.csv`



## Team

- Oskar Wachek (oskar.wachek@epfl.ch)
- Konstantinos Ladakis (konstantinos.ladakis@epfl.ch)
- Remigiusz Sek (remigiusz.sek@epfl.ch)

Supervisor: Angelo Cuzzola (angelo.cuzzola@epfl.ch), STIP lab (Prof. Gaétan de Rassenfosse), EPFL.
