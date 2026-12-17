import sklearn
import numpy as np
import pandas as pd
import os
import re
import requests
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
from tqdm import tqdm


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

    for eps in tqdm(eps_values):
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