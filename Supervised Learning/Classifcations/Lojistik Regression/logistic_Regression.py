'''
Lojistik Regresyon:
Sonuçları olasılık cinsinden hesaplar, 0–1 arası çıktı üretir.
(Örnek: %80 olasılıkla spam e-posta.)
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score


# Model ve scaler
sc = StandardScaler()
lor = LogisticRegression()

# Veri yükle

data = pd.read_csv("C:/CSV/urun.csv")
print("Sütunlar:", data.columns)

# Veri kontrol
print("First 5:\n", data.head(), "\nLast 5:\n", data.tail())

# Özellikler ve hedef
x = data.iloc[:, 0:2].values
y = data.iloc[:, 2].values

# Sınıflar
s = data[data.iloc[:, 2] == 0]
b = data[data.iloc[:, 2] == 1]
print("Sıfırlar Sınıflandırma:\n", s, "\nBirler Sınıflandırma:\n", b)

# Bölme
x_train, x_test, y_train, y_test = tts(x, y, test_size=0.3, random_state=15)

# Ölçekleme
x_train1 = sc.fit_transform(x_train)
x_test1 = sc.transform(x_test)

# Model eğitimi
lor.fit(x_train1, y_train)
y_pred = lor.predict(x_test1)

# Başarı oranı
cm = confusion_matrix(y_test, y_pred)
rs = accuracy_score(y_test, y_pred)
print("Confusion Matrix:\n", cm)
print("Başarılı tahmin oranı:", rs)

# Görselleştirme
plt.scatter(s["yaş"], s["maaş"], color="y", label="Satın almayanlar (0)")
plt.scatter(b["yaş"], b["maaş"], color="b", label="Satın alanlar (1)")
plt.scatter(x_test[:, 0], x_test[:, 1], c=y_pred, cmap="coolwarm", marker='*', s=100, edgecolor="k", label="Tahminler")
plt.xlabel("yaş")
plt.ylabel("maaş")
plt.legend()
plt.show()

f, ax= plt.subplots(figsize=(5,5))
sns.heatmap(cm,annot=True,linewidths=0.5,linecolor="r",fmt="0f",ax=ax)
plt.xlabel("y_pred")
plt.ylabel("y_True")
plt.show()


