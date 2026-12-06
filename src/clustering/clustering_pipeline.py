from clustering_tools import dimensionality_reduction, DBSCAN_embeddings, HDBSCAN_embeddings, display_clusters, LLM_cluster_label, \
    explained_variance, k_distance_plot, dbscan_eps_sweep
import numpy as np
import pandas as pd
import argparse
import os
from argparse import Namespace
import pickle

def parse_args() -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimensions", type=int, required=True)
    parser.add_argument("--method", type = str, default = "DBSCAN") #DBSCAN or HDBSCAN
    parser.add_argument("--eps", type=float, default = 0.024)
    parser.add_argument("--min_samples", type=int, default = 5)
    parser.add_argument("--only_label", type = int, default = 0)

    return parser.parse_args()

if __name__ == "__main__":

    # the pipeline goes from embeddings to a csv files with the clusters


    args = parse_args()


    _RCP_API_KEY =  os.getenv('_RCP_API_KEY')

    _RCP_API_KEY="sk-4OXKExr0TKIp6RazpowDYA"
    
    if not args.only_label:

    
        chunk_df = pd.read_parquet("chunk/candidates.parquet")
        texts = chunk_df["text"]
        embeddings = chunk_df["embedding"]
        embeddings = np.vstack(embeddings)
        

        reduced_embeddings = dimensionality_reduction(embeddings, args.dimensions, "PCA")

        if args.method == "DBSCAN":


            clusters =  DBSCAN_embeddings(reduced_embeddings, eps = args.eps, min_samples=args.min_samples)

        elif args.method == "HDBSCAN":
            clusters = HDBSCAN_embeddings(reduced_embeddings, min_samples=args.min_samples)
        chunk_df["cluster"] = clusters

        chunk_df.to_parquet("results/labeled_chunks.parquet")
    else:

        chunk_df = pd.read_parquet("results/labeled_chunks.parquet")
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


    

    for cluster in cluster_descriptions:

        print(f"CLUSTER {cluster}, {len(cluster_dict[cluster])} chunks: {cluster_descriptions[cluster]}\n")

        for i in list(cluster_dict[cluster])[:3]:
            print(i)
            print("\n")

        print('\n\n\n')
    
    with open("results/cluster_descriptions.pickle", "wb") as filea:
        pickle.dump(cluster_descriptions, filea)











     






