from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Rastgele veri
data = np.random.rand(300, 5) * 100

# Ölçekleme
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# PCA uygulama
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Görselleştirme
plt.scatter(X_pca[:, 0], X_pca[:, 1], c='blue', s=50)
plt.title("PCA 2B Görselleştirme")
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.show()

# Açıklanan varyans
print("Açıklanan varyans oranları:", pca.explained_variance_ratio_)
