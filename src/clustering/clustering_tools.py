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

        pca = sklearn.decomposition.PCA(n_components=final_components)
        reduced_embeddings = pca.fit_transform(embeddings)

    elif method == "t-SNE":

        tsne = sklearn.manifold.TSNE(final_components, perplexity = perplexity)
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
            

def LLM_cluster_label(labels, original_chunks, api_key, instruction = "", max_tokens = 10000, model = "zai-org/GLM-5.3-Flash",
                     temperature = 0.1, max_char = 5000):
    '''
    Returns a description of clusters done by a LLM, using the EPFL inference service

    Parameters:
    labels: a list of cluster labels for each original chunk
    original_chunks: a list of original string chunks from which embeddings were later calculated
    api_key: API key for the RCP AI as a Service portal
    instruction: prompt for the LLM, which will be put before the cluster text
    max_length: int, maximum number of characters in each cluster (to limit the LLM token usage)
    model: model that will be used for labelling, "zai-org/GLM-5.3-Flash" or "epfl-aiaas/small"
    temperature: float, temperature of the model

    Output:
    result: dict with key of cluster_id and a value of cluster description
    '''

    cluster_dict = display_clusters(labels, original_chunks, show = False)
    cluster_description_dict = {}
    
    for cluster_id, chunks in tqdm(cluster_dict.items(), desc='Labelling clusters'):

        chunks_together = ""
        for chunk in chunks:
            chunks_together += str(chunk) + "\n"

        request_body = {
            "model": model,
            "messages": [
                {"role": "system", "content": instruction},
                {
                    "role": "user",
                    "content": f"These chunks are the basis for description: \n {chunks_together}"[:max_char],
                },
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
                
        }

        if model == "zai-org/GLM-5.3-Flash":
            request_body["reasoning_effort"] = "low"
        
        for _ in range(5):
            response = requests.post(
                "https://inference.rcp.epfl.ch/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=request_body,
                timeout=120,
            )

            if response.status_code != 429:
                break

            wait = int(response.headers.get("Retry-After") or 60) + 5
            print(f"Rate limited. Retrying in {wait}s...", flush=True)
            time.sleep(wait)
        
        response.raise_for_status()
        payload = response.json()
     
        corrected = payload["choices"][0]["message"]["content"].strip()

        cluster_description_dict[cluster_id] = corrected
        time.sleep(6)
    return cluster_description_dict