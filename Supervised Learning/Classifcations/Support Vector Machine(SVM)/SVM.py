'''
SVM (Support Vector Machine):
Sınıflar arasındaki en iyi ayırıcı sınırı (hyperplane) bulur.
'''
import numpy as np , pandas as pd , matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.svm import SVC

# Model ve scaler
sc = StandardScaler()
sv= SVC(random_state=23)


# Veri yükle
data = pd.read_csv("C:/CSV/urun.csv")
print("Sütunlar:", data.columns)

# Veri kontrol
print("First 5:\n", data.head(), "\nLast 5:\n", data.tail())

# Özellikler ve hedef
x = data.iloc[:, 0:2].values
y = data.iloc[:, 2].values.reshape(-1,1)

# Sınıflar
s = data[data.satınalma == 0]
b = data[data.satınalma == 1]
print("Sıfırlar Sınıflandırma:\n", s, "\nBirler Sınıflandırma:\n", b)

# Bölme
x_train, x_test, y_train, y_test = tts(x, y, test_size=0.31, random_state=60)

# Ölçekleme
x_train1 = sc.fit_transform(x_train)
x_test1 = sc.transform(x_test)

# Model eğitimi
sv.fit(x_train1, y_train.ravel())
y_pred = sv.predict(x_test1)

svs=sv.score(x_test1,y_test)
cm = confusion_matrix(y_test, y_pred)
rs = accuracy_score(y_test, y_pred)
print("Confusion Matrix:\n", cm)
print("RS başarı tahmin:\n", rs)
print("SVS başarı tahmin:\n", svs)

plt.scatter(s["yaş"], s["maaş"], color="y", label="Satın almayanlar (0)")
plt.scatter(b["yaş"], b["maaş"], color="b", label="Satın alanlar (1)")
plt.scatter(x_test[:, 0], x_test[:, 1], c=y_pred, cmap="coolwarm", marker='*', s=100, edgecolor="k", label="Tahminler")
plt.xlabel("yaş")
plt.ylabel("maaş")
plt.legend()
plt.show()