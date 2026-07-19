import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Veri yükleme
data = pd.read_csv("C:/CSV/musteri.csv")

# Sadece gerekli sütunlar (Gelir ve Harcama Skoru)
x = data[["Yillik_Gelir", "Harcama_Skoru"]].values

# Küme sayısını belirlemek için Elbow yöntemi
wcss = []
for i in range(1, 15):
    kmn = KMeans(n_clusters=i, random_state=42)
    kmn.fit(x)
    wcss.append(kmn.inertia_)

plt.plot(range(1, 15), wcss, marker='o')
plt.title("Elbow Yöntemi ile Küme Sayısı Belirleme")
plt.xlabel("Küme Sayısı")
plt.ylabel("WCSS")
plt.show()

# 5 kümeli K-Means modeli
kmn = KMeans(n_clusters=5, random_state=42)
y_head = kmn.fit_predict(x)

# Kümeleme sonuçlarını görselleştir
plt.scatter(x[y_head == 0, 0], x[y_head == 0, 1], s=50, c='red', label='Küme 1')
plt.scatter(x[y_head == 1, 0], x[y_head == 1, 1], s=50, c='blue', label='Küme 2')
plt.scatter(x[y_head == 2, 0], x[y_head == 2, 1], s=50, c='green', label='Küme 3')
plt.scatter(x[y_head == 3, 0], x[y_head == 3, 1], s=50, c='yellow', label='Küme 4')
plt.scatter(x[y_head == 4, 0], x[y_head == 4, 1], s=50, c='purple', label='Küme 5')

# Küme merkezlerini göster
plt.scatter(kmn.cluster_centers_[:, 0], kmn.cluster_centers_[:, 1], s=200, c='black', marker='X', label='Merkezler')

plt.title("K-Means Müşteri Segmentasyonu")
plt.xlabel("Yıllık Gelir (TL)")
plt.ylabel("Harcama Skoru (1-100)")
plt.legend()
plt.show()
