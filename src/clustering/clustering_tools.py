import sklearn
import numpy as np
import pandas as pd
import os
import re
import requests
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import time
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import set_seed
from src.config import RANDOM_SEED

set_seed(RANDOM_SEED)

def dimensionality_reduction(embeddings, final_components = 5, method = "PCA", perplexity = 30):
    '''
    Performs dimensionality reduction using eithe PCA or t-SNE
    
    Parameters:
    embeddings: an Array-like object of dimensions n x d, n - number of chunks, d - initial dimensions
    final_components: int with the dimensions to which embeddings should be reduced
    method: "PCA" or "t-SNE"
    perplexity: float deciding the number of nearest neighbours for t-SNE algorithm

    Output:
    reduced_embeddings: numpy array of dimensions n x dimensions
    '''

    embeddings = np.array(embeddings)
    if method == "PCA":

        pca = sklearn.decomposition.PCA(n_components=final_components, random_state=RANDOM_SEED)
        reduced_embeddings = pca.fit_transform(embeddings)

    elif method == "t-SNE":

        tsne = sklearn.manifold.TSNE(final_components, perplexity = perplexity, random_state=RANDOM_SEED)
        reduced_embeddings = tsne.fit_transform(embeddings)

    return reduced_embeddings
    
    
def DBSCAN_embeddings(embeddings, eps = 0.5, min_samples = 5, _metric = "cosine"):
    '''
    Performs DBSCAN
    
    Parameters:
    embeddings: numpy array after reduction of dimensions, of shape n x d_reduced, n - number of chunks, d_reduced - number of reduced dimensions
    eps: float, maximum distance betwen two points for them to still be considered neighbours
    min_samples: int, minimum number of samples to create a cluster (otherwise points are standalone)

    Output:
    labels: numpy array of labels [0-k] for the data (-1 means no cluster given)
    '''

    DBSCAN_clustering = sklearn.cluster.DBSCAN(eps=eps, min_samples=min_samples, metric = _metric).fit(embeddings)


    return DBSCAN_clustering.labels_

def HDBSCAN_embeddings(embeddings, min_samples = 5, _metric = "cosine"):
    '''
    Performs HDBSCAN
    
    Parameters:
    embeddings: numpy array after reduction of dimensions, of shape n x d_reduced, n - number of chunks, d_reduced - number of reduced dimensions
    min_samples: int, minimum number of samples to create a cluster (otherwise points are standalone)

    Output:
    labels: numpy array of labels [0-k] for the data (-1 means no cluster given)
    '''

    HDBSCAN_clustering = sklearn.cluster.HDBSCAN(min_cluster_size=min_samples, metric = _metric).fit(embeddings)


    return HDBSCAN_clustering.labels_

    

def display_clusters(labels, original_chunks, n_examples = 5, show = True):
    '''
    Displays the example sentences from each cluster and outputs a combined dict of the sentences
    
    Parameterers:
    labels: a list of cluster labels for each original chunk
    original_chunks: a list of original string chunks from which embeddings were later calculated
    n_examples: int, shows this number of examplary chunks from each cluster
    show: bool, if True then prints the examplary chunks

    Output:
    matched_chunks: a dict of clusters, with the item of each label being the list of text chunks in a given cluster.

    '''

    cluster_dict = defaultdict(list)
    
    for label, chunk in zip(labels, original_chunks):
        cluster_dict[label].append(chunk)

    max_cluster = max(cluster_dict.keys())
    if show:
        for cluster_id in range(max_cluster+1): #skips -1
     
            print(f"Cluster {cluster_id}: {len(cluster_dict[cluster_id])} chunks")
            for sentence in pd.Series(cluster_dict[cluster_id]).sample( min(n_examples, len(cluster_dict[cluster_id]))):
                print(sentence)
                print("\n")
            print("------")
            print("\n\n")

    return cluster_dict
            

def LLM_cluster_label(labels, original_chunks,
                      instruction="", max_tokens=10_000,
                      model="Qwen/Qwen3-14B",
                      max_char=5000):

    tokenizer = AutoTokenizer.from_pretrained(model)

    llm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda").eval()

    cluster_dict = display_clusters(labels, original_chunks, show=False)
    cluster_dict.pop(-1, None)
    cluster_description_dict = {}

    for cluster_id, chunks in tqdm(cluster_dict.items(), desc="Labelling clusters"):

        chunks_together = ""
        for chunk in chunks:
            chunks_together += str(chunk) + "\n"

        messages = [
            {"role": "system", "content": instruction},
            {
                "role": "user",
                "content": f"These chunks are the basis for description: \n {chunks_together}"[:max_char]
            }
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False
        ).to(llm.device)

        with torch.inference_mode():
            output = llm.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False
            )

        corrected = tokenizer.decode(
            output[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        ).strip()

        cluster_description_dict[cluster_id] = corrected

    return cluster_description_dict