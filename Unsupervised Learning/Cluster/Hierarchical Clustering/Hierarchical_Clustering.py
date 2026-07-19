import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
from sklearn.cluster import AgglomerativeClustering



# Veri yükleme
data = pd.read_csv("C:/CSV/musteri.csv")

# Sadece gerekli sütunlar (Gelir ve Harcama Skoru)
x = data[["Yillik_Gelir", "Harcama_Skoru"]].values

# VERİ OLUŞTURMA
ac= AgglomerativeClustering(n_clusters=5)# en az 4 sayı verebilirim sadece bu kod geçerli.
den=sch.dendrogram(sch.linkage(x, method="ward"))

y_head = ac.fit_predict(x)

# Kümeleme sonuçlarını görselleştir

plt.title("Drogram")
plt.show()

# Kümeleme sonuçlarını görselleştir
plt.scatter(x[y_head == 0, 0], x[y_head == 0, 1], s=50, c='red', label='Küme 1')
plt.scatter(x[y_head == 1, 0], x[y_head == 1, 1], s=50, c='blue', label='Küme 2')
plt.scatter(x[y_head == 2, 0], x[y_head == 2, 1], s=50, c='green', label='Küme 3')
plt.scatter(x[y_head == 3, 0], x[y_head == 3, 1], s=50, c='yellow', label='Küme 4')
plt.scatter(x[y_head == 4, 0], x[y_head == 4, 1], s=50, c='purple', label='Küme 5')
plt.show()




