from src.clustering.clustering_tools import dimensionality_reduction, DBSCAN_embeddings, HDBSCAN_embeddings, display_clusters, LLM_cluster_label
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
    parser.add_argument("--only_label", type = int, default = 0) # No clustering, only LLM labeling
    parser.add_argument("--input_path", type = Path )
    parser.add_argument("--output_dir", type = Path)

    return parser.parse_args()

if __name__ == "__main__":

    # the pipeline goes from embeddings to a csv files with the clusters


    args = parse_args()

    input_path = args.input_path
    if input_path == None:
        if not args.only_label:
            input_path = "data/retrieval/candidates.parquet" 
        else:
            input_path = "data/clustering/labeled_chunks.parquet" 

    output_dir = args.output_dir
    if output_dir == None:
        output_dir =  "data/clustering"
    

    _RCP_API_KEY =  os.getenv('_RCP_API_KEY')

    
    
    if not args.only_label:

    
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
    else:

        chunk_df = pd.read_parquet(input_path)
        texts = chunk_df["text"]
        embeddings = chunk_df["embedding"]
        clusters = chunk_df["cluster"]

    # Change the prompt here
    prompt = "Based on the following sentences from legal documents, describe each set of sentences in single sentence or phrase." \
        " For example if the sentences all mention copyright, output 'Copyright issues'"

    prompt = """You are an expert in AI law and policy. You are helping build a taxonomy of the
        REGULATORY DIMENSIONS of artificial intelligence: the distinct issues, activities, risks,
        or sectors that laws, policies and academic work address when regulating AI.

        Below are paragraphs from legal and academic documents. A clustering algorithm grouped them
        together, so they likely share a theme, but some paragraphs may be noise.

        Your task: identify the single regulatory dimension that best describes what MOST of these
        paragraphs are about, and give it a short label.

        Guidelines for the label:
        - 2–6 words, a noun phrase, in English.
        - Name the specific regulatory issue, not the legal form. Good: "Facial recognition in public
        spaces". Bad: "Article 5 prohibitions".
        - Aim for a middle level of specificity:
            Too broad:  "AI regulation", "Legal issues", "Ethics"
            Too narrow: "Clearview AI fine in Italy 2022"
            Good:       "Copyright and AI training data", "Data centre energy and infrastructure",
                        "Biometric surveillance by police", "Liability for AI-caused harm",
                        "Deepfakes and election integrity", "Algorithmic discrimination in hiring",
                        "Frontier model compute thresholds", "AI in medical devices"
        - If the paragraphs combine two closely linked aspects, name the shared dimension and not
        both (e.g. "Transparency of AI-generated content", not "Labelling and watermarking and disclosure").
        - Ignore outlier paragraphs that don't fit the majority theme.
        - If the cluster is mostly non-substantive (definitions, procedural or administrative clauses,
        citations, document headers, boilerplate), use the label "NON-SUBSTANTIVE: <short type>".
        - If there is no coherent theme, use the label "INCOHERENT".

        Respond ONLY with the 2-6 word label.

        """
    
    cluster_descriptions = LLM_cluster_label(clusters, texts, _RCP_API_KEY, instruction=prompt)

    
    cluster_dict = display_clusters(clusters, texts, n_examples=5, show = False)

    cluster_description_df = pd.DataFrame({"cluster_id" : list(cluster_descriptions.keys()), 'label' : list(cluster_descriptions.values())})
    
    cluster_description_df.to_csv(output_dir + "/cluster_descriptions.csv")











     






