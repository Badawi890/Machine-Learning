from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt

# Veri oluşturma
X = np.random.rand(300, 10)

# Yeni sklearn 1.5+ uyumlu t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    max_iter=1000,      
    learning_rate='auto',
    init='pca',
    random_state=42
)

# Modeli eğit
X_tsne = tsne.fit_transform(X)

# Görselleştir
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c='orange', s=50)
plt.title("t-SNE Görselleştirme (sklearn >=1.5)")
plt.xlabel("t-SNE1")
plt.ylabel("t-SNE2")
plt.show()
