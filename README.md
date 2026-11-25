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

The preprocessing pipeline extracts text from PDF, HTML and JSONL documents and splits it into chunks for subsequent analysis and embedding generation.

Run:

```bash
python -m src.preprocessing
```

**Input:** `data/raw/`

**Output:** `data/chunks/preprocessed_chunks.parquet`

The resulting Parquet file contains the extracted text chunks along with their document identifiers and associated metadata.

## Team

- Oskar Wachek (oskar.wachek@epfl.ch)
- Konstantinos Ladakis (konstantinos.ladakis@epfl.ch)
- Remigiusz Sek (remigiusz.sek@epfl.ch)

Supervisor: Angelo Cuzzola (angelo.cuzzola@epfl.ch), STIP lab (Prof. Gaétan de Rassenfosse), EPFL.
