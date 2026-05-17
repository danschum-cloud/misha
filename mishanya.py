import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# -------------------- KMEANS С НУЛЯ --------------------

def my_kmeans(X, k, max_iters=100, tol=1e-4):
    np.random.seed(42)

    # случайные центры
    centroids = X[np.random.choice(X.shape[0], k, replace=False)]

    for _ in range(max_iters):
        clusters = [[] for _ in range(k)]

        # распределение точек
        for x in X:
            distances = np.linalg.norm(centroids - x, axis=1)
            cluster_idx = np.argmin(distances)
            clusters[cluster_idx].append(x)

        # пересчёт центров
        new_centroids = []
        for cluster in clusters:
            if len(cluster) == 0:
                new_centroids.append(centroids[len(new_centroids)])
            else:
                new_centroids.append(np.mean(cluster, axis=0))

        new_centroids = np.array(new_centroids)

        # проверка сходимости
        shift = np.linalg.norm(new_centroids - centroids)
        if shift < tol:
            break

        centroids = new_centroids

    # формируем метки
    labels = []
    for x in X:
        distances = np.linalg.norm(centroids - x, axis=1)
        labels.append(np.argmin(distances))

    return np.array(labels), centroids


# -------------------- ПОДБОР K --------------------

def find_best_k(X, max_k=10):
    scores = []

    for k in range(2, max_k + 1):
        labels, _ = my_kmeans(X, k)
        score = silhouette_score(X, labels)
        scores.append(score)

    best_k = np.argmax(scores) + 2
    return best_k, scores


# -------------------- MAIN --------------------

def main():
    # загрузка данных
    df = pd.read_csv(r"C:\Users\Данила\Downloads\data.csv")

    X = df.values

    # масштабирование (ОБЯЗАТЕЛЬНО)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # подбор числа кластеров
    best_k, scores = find_best_k(X_scaled, max_k=10)
    print(f"Optimal number of clusters: {best_k}")

    # финальная кластеризация
    labels, centroids = my_kmeans(X_scaled, best_k)

    # визуализация через PCA
    X_2d = PCA(n_components=2).fit_transform(X_scaled)

    plt.figure(figsize=(8, 6))
    for cluster in range(best_k):
        points = X_2d[labels == cluster]
        plt.scatter(points[:, 0], points[:, 1], label=f"Cluster {cluster}")

    plt.title("Clustering result (PCA projection)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()