'''
Naive Bayes:
Olasılık hesabına dayanır; değişkenlerin birbirinden bağımsız olduğunu varsayar.
(Örnek: bir kelimenin “spam” olma olasılığına göre e-posta sınıflandırma.)
'''
#Naive Bayes:  işlemler olasılık hesabı göre yapılan bir Algoritma

import numpy as np , pandas as pd , matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import confusion_matrix, accuracy_score
#Naive Bayes yöntemler:
# 1)GaussianNB: tahmin edeceğimiz veri ya da kolon sürekli.
# 2)BenoulliNB: tahmin edilen veri ikili ise  yani sigare içiyor mu? içmiyor mu? gibi.
# 3)MultinominalNB: integer sayılardan oluşuyorsa.
from sklearn.naive_bayes import GaussianNB, BernoulliNB

# Model ve scaler
sc = StandardScaler()
# 1)GaussianNB:
gnb= GaussianNB()
# 2)BenoulliNB:
ber= BernoulliNB()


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
x_train, x_test, y_train, y_test = tts(x, y, test_size=0.3, random_state=45)

# Ölçekleme
x_train1 = sc.fit_transform(x_train)
x_test1 = sc.transform(x_test)

# 1) Model eğitimi for GaussianNB:
gnb.fit(x_train1, y_train.ravel())
y_pred1= gnb.predict(x_test1)
nb1=gnb.score(x_test1,y_test)

cm1= confusion_matrix(y_test, y_pred1)
rs1= accuracy_score(y_test, y_pred1)
print("Confusion Matrix1:\n", cm1)
print("RS1 başarı tahmin:\n", rs1)
print("GaussianNB başarı tahmin:\n", nb1)


# 2) Model eğitimi for BenoulliNB:
ber.fit(x_train1, y_train.ravel())
y_pred2= ber.predict(x_test1)

nb2=ber.score(x_test1,y_test)
cm2= confusion_matrix(y_test, y_pred2)
rs2= accuracy_score(y_test, y_pred2)
print("Confusion Matrix2:\n", cm2)
print("RS2 başarı tahmin:\n", rs2)
print("BenoulliNB tahmin:\n", nb2)


if nb1> nb2:
    print(f"uygun olan GaussianNB:{nb1} ")
elif nb2>nb1:
    print(f"uygun olan BenoulliNB:{nb2} ")
else:
    print(f"NBC Uygun olan ikisi hem GaussianNB:{nb1} hemde BenoulliNB:{nb2} ")


