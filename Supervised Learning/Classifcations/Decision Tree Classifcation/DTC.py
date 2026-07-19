'''
Decision Tree (Karar Ağacı):
Veriyi koşullara göre dallara ayırır, if–else yapısına benzer çalışır.
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler 
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# Model ve scaler
sc = StandardScaler()
dtc=DecisionTreeClassifier()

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
x_train, x_test, y_train, y_test = tts(x, y, test_size=0.43, random_state=60)#shuffle= True: rastgele veriler sayı veriyor.

# Ölçekleme
x_train1 = sc.fit_transform(x_train)
x_test1 = sc.transform(x_test)

# 1) Model eğitimi:
dtc.fit(x_train1, y_train.ravel())
y_pred1= dtc.predict(x_test1)
nb1=dtc.score(x_test1,y_test)

cm1= confusion_matrix(y_test, y_pred1)
rs1= accuracy_score(y_test, y_pred1)
print("Confusion Matrix:\n", cm1)
print("RS başarı tahmin:\n", rs1)
print("başarı tahmin:\n", nb1)

plt.scatter(s["yaş"], s["maaş"], color="r", label="Satın almayanlar (0)")
plt.scatter(b["yaş"], b["maaş"], color="b", label="Satın alanlar (1)")

plt.show()



