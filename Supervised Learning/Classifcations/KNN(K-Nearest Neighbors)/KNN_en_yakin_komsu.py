'''
KNN (K-Nearest Neighbors):
Yeni veriyi en yakın komşularının sınıfına göre sınıflandırır.
(Örnek: komşuların çoğu “kedi” ise o da kedidir.)
'''
import numpy as np , pandas as pd , matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.neighbors import KNeighborsClassifier

# Model ve scaler
sc = StandardScaler()
knn=KNeighborsClassifier(n_neighbors=7)

# Veri yükle
data = pd.read_csv("C:/CSV/urun.csv")
print("Sütunlar:", data.columns)

# Veri kontrol
print("First 5:\n", data.head(), "\nLast 5:\n", data.tail())

# Özellikler ve hedef
x = data.iloc[:, 0:2].values
y = data.iloc[:, 2].values
# Sınıflar
s = data[data.satınalma == 0]
b = data[data.satınalma == 1]
print("Sıfırlar Sınıflandırma:\n", s, "\nBirler Sınıflandırma:\n", b)

# Bölme
x_train, x_test, y_train, y_test = tts(x, y, test_size=0.2, random_state=60)

# Ölçekleme
x_train1 = sc.fit_transform(x_train)
x_test1 = sc.transform(x_test)

# Model eğitimi
knn.fit(x_train1, y_train)
y_pred = knn.predict(x_test1)

# Başarı oranı
KNn= knn.score(x_test1,y_test)
cm = confusion_matrix(y_test, y_pred)
rs = accuracy_score(y_test, y_pred)
print("Confusion Matrix:\n", cm)
print("KNN başarı tahmin:\n", KNn)
scoreliste= []
for i in range(1,30):
    knn2= KNeighborsClassifier(n_neighbors=i)
    fit=knn2.fit(x_train1,y_train)
    sco=scoreliste.append(knn2.score(x_test1,y_test))
print("KNN2:\n",knn2)


# Görselleştirme
plt.plot(range(1,30),scoreliste)
plt.xlabel("komşu sayısı")
plt.ylabel("doğruluk")
plt.show()


plt.scatter(s["yaş"], s["maaş"], color="y", label="Satın almayanlar (0)")
plt.scatter(b["yaş"], b["maaş"], color="b", label="Satın alanlar (1)")
plt.scatter(x_test[:, 0], x_test[:, 1], c=y_pred, cmap="coolwarm", marker='*', s=100, edgecolor="k", label="Tahminler")
plt.xlabel("yaş")
plt.ylabel("maaş")
plt.legend()
plt.show()




