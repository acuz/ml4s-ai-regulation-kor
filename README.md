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

Embedding generation uses PyTorch and automatically selects CUDA, MPS or CPU. The local cluster labelling
stage uses Qwen3-14B in bfloat16 on CUDA and requires a GPU with sufficient memory. The model weights are
downloaded on first use if they are unavailable in the local cache.

## Usage

All commands should be executed from the repository root with the virtual environment activated.
Place the raw documents used in the experiment under `data/raw/` and provide the initial query set in
`data/queries/queries.csv`. The query set and generated intermediate files are stored locally outside Git.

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

The embedding pipeline uses [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) to generate multilingual vector representations of document chunks and retrieval queries.

Document chunks and queries are encoded using `encode_document()` and `encode_query()`, respectively. The resulting 4096-dimensional embeddings are L2-normalized and stored in float32 format.

Run:

```bash
python -m src.embeddings
```

**Input:**

- `data/chunks/preprocessed_chunks.parquet`
- `data/queries/queries.csv`

The query CSV must contain a unique `query_id` for each query and a `query` column containing its text.

**Output:**

- `data/embeddings/Qwen3-Embedding-8B/chunks/batch_*.parquet`
- `data/embeddings/Qwen3-Embedding-8B/queries/queries.parquet`

Chunk embeddings are saved in Parquet checkpoints of 500 chunks. If generation is interrupted, rerunning
the command identifies previously embedded chunk IDs and processes the remaining chunks.

Query embeddings are stored separately and reused whenever the corresponding output file exists. To embed
only queries, using existing document chunk embeddings, run

```bash
python -m src.embeddings --queries-only
```

The `--query-file` and `--query-embeddings` arguments specify alternative query input and embedding output
paths. The `--chunks-file` and `--chunk-embeddings` arguments specify the chunk input and checkpoint directory.
If the query set or embedding configuration changes, use a fresh output path or regenerate the affected embeddings.

Model and inference parameters, including batch size (4), maximum sequence length and checkpoint size (500),
are defined in [`src/embeddings/config.py`](src/embeddings/config.py).

### 3. Semantic retrieval

The retrieval pipeline identifies potentially relevant passages by computing the cosine similarity between
the query and document chunk embeddings. Because the embeddings are L2-normalized, similarities are
computed by matrix multiplication.

For each query, the top-k most similar chunks are retrieved. Matches across queries are then aggregated by
chunk ID to create a unique set of candidate passages for subsequent clustering and labelling.

```bash
python -m src.retrieval
```

**Input:**

- `data/chunks/preprocessed_chunks.parquet`
- `data/embeddings/Qwen3-Embedding-8B/chunks/`
- `data/embeddings/Qwen3-Embedding-8B/queries/queries.parquet`

**Output:**

- `data/retrieval/chunks/retrieval_results.parquet`
- `data/retrieval/chunks/candidates.parquet`

The retrieval results contain query IDs, chunk IDs, cosine similarity scores and retrieval ranks for each match.

The candidates dataset contains one row per retrieved chunk, including the original text, document metadata,
chunk embedding and the following aggregated retrieval statistics.

| Column | Description |
|---|---|
| `max_similarity` | Highest similarity across queries retrieving the chunk |
| `mean_similarity` | Mean similarity across queries retrieving the chunk |
| `matched_queries` | Number of distinct queries retrieving the chunk |
| `best_rank` | Lowest retrieval rank across those queries |

The standard run uses `TOP_K` (currently 1,000 per query) from [`src/retrieval/config.py`](src/retrieval/config.py).
The `--chunks-file`, `--chunk-embeddings` and `--query-embeddings` arguments can select alternative inputs,
and `--output-dir` specifies an alternative output directory. By default, the output directory is derived
from the chunk dataset filename, excluding its `preprocessed_` prefix and file extension.

#### Sensitivity analysis

Multiple retrieval depths can be compared using the same embeddings.

```bash
python -m src.retrieval --k 100 250 500 1000
```

Each cutoff writes `retrieval_results.parquet` and `candidates.parquet` under `data/retrieval/chunks/k_<k>/`.
For example, the candidate set for k=1000 is stored in `data/retrieval/chunks/k_1000/candidates.parquet`.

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

- `data/retrieval/chunks/candidates.parquet`


**Output:**

- `data/clustering/labeled_chunks.parquet`

The output contains the retrieved passages and their cluster assignments. The cluster ID `-1` denotes noise.
To use HDBSCAN, set `--method HDBSCAN`. The `--min_samples` argument specifies the minimum cluster size
in the HDBSCAN implementation.


### 5. Cluster labelling

The cluster labelling pipeline uses a locally loaded [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)
language model to identify the regulatory dimension shared by the passages in each cluster. The model is
prompted to generate a short English label, such as a regulatory issue, risk, activity or sector. Noise
points (cluster ID `-1`) are excluded from labelling.

Run:

```bash
python -m src.cluster_labelling
```

**Input:**
- `data/clustering/labeled_chunks.parquet`


**Output:**

- `data/cluster_labeling/cluster_descriptions.csv`

The CSV contains the cluster ID (`cluster_id`), generated label (`label`) and number of passages in the
cluster (`chunks_per_cluster`). The model may also produce `NON-SUBSTANTIVE` or `INCOHERENT` labels when
the passages lack a clear substantive regulatory theme.

### 6. Iterative retrieval

The iterative retrieval pipeline expands the initial set of retrieval queries using the regulatory
dimensions identified through clustering and cluster labelling. This allows successive retrieval rounds
to explore additional regulatory themes present in the corpus.

Starting from the initial queries, each iteration performs the following steps.

1. Generate embeddings for the current query set.
2. Retrieve the top-k document chunks per query using the existing document embeddings.
3. Aggregate the retrieval matches into a unique candidate set and cluster the candidate passages.
4. Generate thematic labels for the clusters using Qwen3-14B.
5. Sort the available labels by cluster size in descending order, remove missing and duplicate labels,
   and select up to `n_descriptions` labels whose text is absent from the current query set.
6. Append the selected labels as new queries and repeat the process.

Each round uses the accumulated query set, including the original seed queries. Document chunk embeddings
are reused throughout the process. Query expansion stops when the maximum number of expansion iterations
is reached or no new unique label text is available. Query deduplication is based on exact text matches.

Run the complete iterative retrieval pipeline after generating the document chunk embeddings in step 2.

```bash
python -m src.run_iterative \
    --iterations 3 \
    --n-descriptions 10 \
    --k 1000 \
    --dimensions 50 \
    --method HDBSCAN \
    --min_samples 5
```

**Parameters**

| Argument | Default | Description |
|---|---|---|
| `--iterations` | 3 | Maximum number of query expansion iterations, following the initial retrieval round |
| `--n-descriptions` | 10 | Maximum number of new cluster labels added per expansion |
| `--k` | 1,000 | Number of chunks retrieved per query, up to the available corpus size |
| `--dimensions` | 50 | Number of PCA dimensions used for clustering |
| `--method` | `DBSCAN` | Clustering method (`DBSCAN` or `HDBSCAN`) |
| `--eps` | 0.17 | DBSCAN neighbourhood radius in cosine distance |
| `--min_samples` | 5 | DBSCAN minimum samples or HDBSCAN minimum cluster size |

Iteration 0 uses only the initial queries. With `--iterations 3`, the pipeline runs up to four retrieval,
clustering and labelling rounds (iterations 0 through 3).

**Input**

- `data/chunks/preprocessed_chunks.parquet`
- `data/queries/queries.csv`
- `data/embeddings/Qwen3-Embedding-8B/chunks/`

**Output**

For the default chunk dataset, HDBSCAN method and k=1,000, each round is stored as follows.

```text
data/iterative/chunks/hdbscan/
└── iteration_<i>/
    ├── queries.csv
    ├── query_embeddings.parquet
    ├── k_1000/
    │   ├── retrieval_results.parquet
    │   └── candidates.parquet
    ├── clustering/
    │   └── labeled_chunks.parquet
    └── cluster_labeling/
        └── cluster_descriptions.csv
```

The query file records the accumulated queries used in that round. The remaining files record the retrieval
matches, candidate passages, cluster assignments and generated regulatory labels. The final completed
iteration contains the results obtained with the expanded query set.

The `--chunks-file` argument can select an alternative preprocessed chunk dataset. Its filename, excluding
the `preprocessed_` prefix and file extension, determines the case directory under `data/iterative/`.



## Team

- Oskar Wachek (oskar.wachek@epfl.ch)
- Konstantinos Ladakis (konstantinos.ladakis@epfl.ch)
- Remigiusz Sek (remigiusz.sek@epfl.ch)

Supervisor: Angelo Cuzzola (angelo.cuzzola@epfl.ch), STIP lab (Prof. Gaétan de Rassenfosse), EPFL.
