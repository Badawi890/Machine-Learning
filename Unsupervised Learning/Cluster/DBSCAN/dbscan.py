import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN

# Veri oluştur
X, _ = make_blobs(n_samples=300, centers=4, cluster_std=1.0, random_state=42)

# DBSCAN modeli
db = DBSCAN(eps=0.8, min_samples=5)
labels = db.fit_predict(X)

# Küme sayısı
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
print(f"Bulunan küme sayısı: {n_clusters}")

# Görselleştir
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='rainbow', s=50)
plt.title("DBSCAN Kümeleme Sonuçları")
plt.show()
