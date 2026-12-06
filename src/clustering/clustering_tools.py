import sklearn
import numpy as np
import pandas as pd
import os
import re
import requests
from collections import Counter, defaultdict
import matplotlib.pyplot as plt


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
                     temperature = 0.1):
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
    
    for cluster_id, chunks in cluster_dict.items():

        chunks_together = ""
        for chunk in chunks:
            chunks_together += str(chunk) + "\n"

        request_body = {
        "model": model,
        "messages": [
            {"role": "system", "content": instruction},
            {
                "role": "user",
                "content": f"These chunks are the basis for description: \n {chunks_together}",
            },
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
            
    }
        if model == "zai-org/GLM-5.3-Flash":
            request_body["reasoning_effort"] = "low"
        response = requests.post(
                "https://inference.rcp.epfl.ch/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=request_body,
                timeout=120,
            )
        
        response.raise_for_status()
        payload = response.json()
     
        corrected = payload["choices"][0]["message"]["content"].strip()

        cluster_description_dict[cluster_id] = corrected

    return cluster_description_dict

        

def explained_variance(embeddings, start = 2, end = 20, method = "PCA"):
    '''
    Presents a graph of explained variance by a given method

    Parameters:
    embeddings: an Array-like object of dimensions n x d, n - number of chunks, d - initial dimensions
    start: int, starting dimension of the iterator, shown on the graph
    final: int, final dimension of the iterator, shown on the graph
    method: PCA or t-SNE, chosen method for dimensionality reduction

    Output:
    result: dataframe of explained variance for each dimension
    '''
    
    n, d = np.asarray(embeddings).shape
    end = min(end, d, n)
    dims = list(range(start, end + 1))
 
    if method.upper() == "PCA":
        pca = sklearn.decomposition.PCA(n_components=end).fit(np.asarray(embeddings))
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        values = [cumulative[k - 1] for k in dims]
        individual_values = [pca.explained_variance_ratio_[k-1] for k in dims]

    result = pd.DataFrame({"dimension": dims, "cum_explained_variance": values, "individual_explained_variance": individual_values})
 
    fig, axs = plt.subplots(1,2)
    fig.set_size_inches(12, 7)
    axs[0].plot(result["dimension"], result["cum_explained_variance"], marker="o", color = "lightblue", alpha = 0.7)
    axs[0].set_xlabel("Number of dimensions")
    axs[0].set_ylabel("Explained variance")
    axs[0].set_title(f"Cummulative explained variance by {method}")
    
    axs[1].plot(result["dimension"], result["individual_explained_variance"], marker="o", color = "lightblue", alpha = 0.7)
    axs[1].set_xlabel("Number of dimensions")
    axs[1].set_ylabel("Explained variance")
    axs[1].set_title(f"Individual explained variance by {method}")
    
    fig.show()
 
    return result




def k_distance_plot(embeddings, min_samples, metric="cosine"):
    '''
    Shows the sorted k-distance plot used to pick eps for DBSCAN

    Parameters:
    embeddings: an Array-like object of dimensions n x d
    min_samples: int, the min_samples you plan to use in DBSCAN
    metric: str, distance metric (same one you will pass to DBSCAN)

    Output:
    distances: sorted array of each point's distance to its min_samples-th neighbour
    '''
    X = np.asarray(embeddings, dtype=float)

    nn = sklearn.neighbors.NearestNeighbors(n_neighbors=min_samples, metric=metric).fit(X)
    dist, _ = nn.kneighbors(X)
    distances = np.sort(dist[:, -1])

    plt.figure(figsize=(8, 5))
    plt.plot(distances)
    plt.xlabel("Points sorted by distance")
    plt.ylabel(f"Distance to {min_samples}-th nearest neighbour")
    plt.title("k-distance plot")
    plt.show()

    return distances


def dbscan_eps_sweep(embeddings, eps_values, min_samples, metric="cosine"):
    '''
    Runs DBSCAN for each eps and shows two graphs:
    1) variance explained (R^2, noise excluded) and share of noise points
    2) number of clusters

    Parameters:
    embeddings: an Array-like object of dimensions n x d
    eps_values: iterable of eps values to try
    min_samples: int, min_samples for DBSCAN
    metric: str, distance metric for DBSCAN

    Output:
    result: dataframe with eps, n_clusters, noise_share, r2
    '''
    X = np.asarray(embeddings, dtype=float)
    rows = []

    for eps in eps_values:
        labels = sklearn.cluster.DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit_predict(X)
        mask = labels != -1
        clusters = np.unique(labels[mask])
        noise_share = 1 - mask.mean()

        Xc, lc = X[mask], labels[mask]
        tss = ((Xc - Xc.mean(axis=0)) ** 2).sum()
        wss = sum(((Xc[lc == c] - Xc[lc == c].mean(axis=0)) ** 2).sum()
                    for c in clusters)
        r2 = 1 - wss / tss if tss > 0 else np.nan # r^2 as 1- within_clusters_squared_distance/outside_clusters_squared_distance
        # might not be best for DBSCAN, but it's the best we have

        rows.append({"eps": eps, "n_clusters": len(clusters),
                     "noise_share": noise_share, "r2": r2})

    result = pd.DataFrame(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(result["eps"], result["r2"], label="Variance explained (R², no noise)")
    ax1.plot(result["eps"], result["noise_share"], label="Share of noise points")
    ax1.set_xlabel("eps")
    ax1.set_ylabel("Share")
    ax1.set_title("Variance explained and noise")
    ax1.legend()

    ax2.plot(result["eps"], result["n_clusters"], color="tab:green")
    ax2.set_xlabel("eps")
    ax2.set_ylabel("Number of clusters")
    ax2.set_title("Number of clusters")

    plt.tight_layout()
    plt.show()

    return result
    




