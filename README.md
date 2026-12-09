# Measuring AI regulatory stringency from legal texts

ML4Science project, CS-433 Machine Learning, EPFL, autumn 2026. Hosted by the STIP lab.

How strict is AI regulation, and how does it compare across countries? The project builds a multilingual
ML pipeline that retrieves and classifies provisions in AI regulations and turns them into a comparable
cross-country stringency index. It also asks how robust that index is, and how much it depends on modelling
and aggregation choices.

The data sources are described in [data/README.md](data/README.md).



### 4. Chunk clustering

The clustering pipeline gathers thematically similar chunks together, based on the previously generated embeddings.

Using a chosen method (DBSCAN or HDBSCAN) and parameters (minimum number of passages in a cluster and eps), the chunks are clustered.

After running the previous part of the pipeline, user has to inspect the graphs in the `src/clustering/clustering_dimension_testing.ipynb` to pick the proper paramaters.

Then run:

```bash
python -m src.clustering --eps x --min_samples n
```

**Input:**
- `data/retrieval/candidates.parquet`


**Output:**

- `data/clustering/labeled_chunks.parquet`

### 5. Cluster labeling (NOT SEPARATED FROM THE PREVIOUS PIPELINE YET)

The cluster labeling pipeline labels each cluster to describe the theme which is prevalent in the chunks.

Run:

```bash
python -m src.cluster_labeling
```

**Input:**
- `data/clustering/labeled_chunks.parquet`


**Output:**

- `data/clustering/cluster_descriptions.csv`


## Team

- Oskar Wachek (oskar.wachek@epfl.ch)
- Konstantinos Ladakis (konstantinos.ladakis@epfl.ch)
- Remigiusz Sek (remigiusz.sek@epfl.ch)

Supervisor: Angelo Cuzzola (angelo.cuzzola@epfl.ch), STIP lab (Prof. Gaétan de Rassenfosse), EPFL.
