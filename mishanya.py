import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from tqdm import tqdm


def matr(data):
    data = pd.DataFrame(data)
    corr_matr = data.corr()
    sns.set_style('whitegrid')
    sns.heatmap(corr_matr, cmap='viridis', annot=False)
    plt.show()


def optimal_k(data, n=10, sample_size=1000):
    if data.shape[0] > sample_size:
        idx = np.random.choice(data.shape[0], sample_size, replace=False)
        data_sample = data[idx]
    else:
        data_sample = data

    sc = []
    k_s = [i for i in range(2, n + 1)]
    ints = []

    for i in tqdm(range(2, n + 1)):
        km = KMeans(n_clusters=i, n_init=3, max_iter=100, random_state=42)
        km.fit(data_sample)
        ints.append(km.inertia_)
        labels = km.labels_
        sc.append(silhouette_score(data_sample, labels))

    max_value = max(sc)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(k_s, ints)
    plt.title('Elbow')

    plt.subplot(1, 2, 2)
    plt.plot(k_s, sc)
    plt.title('Silhouette')

    plt.tight_layout()
    plt.show()

    return sc.index(max_value) + 2


def main():
    data = pd.read_csv('/Users/Данила/Downloads/data.csv')

    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data_scaled)

    optimal = optimal_k(data_scaled, n=8)

    km = KMeans(n_clusters=optimal, n_init=5, max_iter=100, random_state=42)
    km.fit(data_scaled)
    labels = km.labels_

    plt.scatter(data_2d[:, 0], data_2d[:, 1], s=3, c=labels, cmap="tab10", alpha=0.6)
    plt.show()


if __name__ == '__main__':
    main()