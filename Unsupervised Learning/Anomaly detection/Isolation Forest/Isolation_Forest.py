from sklearn.ensemble import IsolationForest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Veri oluşturma (çoğu normal, bazı anormal)
rng = np.random.RandomState(42)
X = 0.3 * rng.randn(300, 2)
X_outliers = rng.uniform(low=-4, high=4, size=(20, 2))
X_total = np.r_[X + 2, X - 2, X_outliers]

# Model
iso = IsolationForest(contamination=0.05, random_state=42)
y_pred = iso.fit_predict(X_total)

# Görselleştirme
plt.scatter(X_total[:, 0], X_total[:, 1], c=y_pred, cmap='coolwarm', s=50)
plt.title("Isolation Forest Anomali Tespiti (-1 = Anormal)")
plt.show()

# Kaç tane anomali bulundu
print("Anormal veri sayısı:", list(y_pred).count(-1))
