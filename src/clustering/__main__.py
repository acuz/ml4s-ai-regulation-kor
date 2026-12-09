from src.clustering.clustering_tools import dimensionality_reduction, DBSCAN_embeddings, HDBSCAN_embeddings
import numpy as np
import pandas as pd
import argparse
import os
from pathlib import Path
from argparse import Namespace

def parse_args() -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimensions", type=int, required=True)
    parser.add_argument("--method", type = str, default = "DBSCAN") #DBSCAN or HDBSCAN
    parser.add_argument("--eps", type=float, default = 0.024) # Not needed for HDBSCAN
    parser.add_argument("--min_samples", type=int, default = 5)
    parser.add_argument("--input_path", type = Path )
    parser.add_argument("--output_dir", type = Path)

    return parser.parse_args()

if __name__ == "__main__":

    args = parse_args()

    input_path = args.input_path
    if input_path == None:
        input_path = "data/retrieval/candidates.parquet" 

    output_dir = args.output_dir
    if output_dir == None:
        output_dir =  "data/clustering"

    
    chunk_df = pd.read_parquet(input_path)
    texts = chunk_df["text"]
    embeddings = chunk_df["embedding"]
    embeddings = np.vstack(embeddings)
        

    reduced_embeddings = dimensionality_reduction(embeddings, args.dimensions, "PCA")

    if args.method == "DBSCAN":

        clusters =  DBSCAN_embeddings(reduced_embeddings, eps = args.eps, min_samples=args.min_samples)

    elif args.method == "HDBSCAN":
        clusters = HDBSCAN_embeddings(reduced_embeddings, min_samples=args.min_samples)

    chunk_df["cluster"] = clusters

    chunk_df.to_parquet(output_dir + "/labeled_chunks.parquet")
    











     






