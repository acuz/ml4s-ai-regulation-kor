from src.clustering.clustering_tools import LLM_cluster_label
import numpy as np
import pandas as pd
import argparse
import os
from pathlib import Path
from argparse import Namespace
from collections import Counter
from dotenv import load_dotenv


def parse_args() -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type = Path )
    parser.add_argument("--output_dir", type = Path)

    return parser.parse_args()

if __name__ == "__main__":

    # the pipeline goes from embeddings to a csv files with the clusters


    args = parse_args()

    input_path = args.input_path or Path("data/clustering/labeled_chunks.parquet")
    output_dir = args.output_dir or Path("data/cluster_labeling")
    output_dir.mkdir(parents=True, exist_ok=True)
    

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    _RCP_API_KEY =  os.getenv('_RCP_API_KEY')

    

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
    
    cluster_descriptions = LLM_cluster_label(labels=clusters, original_chunks=texts, instruction=prompt, model="Qwen/Qwen3-14B", max_tokens=64)

    

    cluster_description_df = pd.DataFrame({"cluster_id" : list(cluster_descriptions.keys()), 'label' : list(cluster_descriptions.values())})
    cluster_counter = Counter(clusters)
    cluster_description_df["chunks_per_cluster"] = cluster_description_df.cluster_id.map(cluster_counter)


    cluster_description_df.to_csv(output_dir / "cluster_descriptions.csv", index=False)
