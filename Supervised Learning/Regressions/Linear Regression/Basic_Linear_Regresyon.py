'''
Lineer Regresyon:
Girdi ve çıktı arasındaki doğrusal ilişkiyi bulur.
(Örnek: evin alanı artarsa fiyat da artar.).

'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler as ss  #Standart Sklearn şöyle çalışıyor.
sc= ss()
from sklearn.linear_model import LinearRegression 
lr= LinearRegression()

data= pd.read_csv("C:/CSV/maaş.csv")


head=data.head()
tail=data.tail()
x= data.iloc[:,1].values.reshape(-1,1)
y= data.iloc[:,2].values.reshape(-1,1)
print("head:",head,"\ntail:\n",tail,"\nIloc:\n",x,"\nIloc1:\n",y)



# veriler seti eğitim ve test olarak bölmesi gerekiyor
x_train,x_test,y_train,y_test=tts(x,y, test_size= 0.3, random_state=12)

print("x train:\n",x_train,"\n","x test:\n", x_test,"\n",
      "y train:\n",y_train,"\n","y test:\n",y_test)


LR=lr.fit(x_train,y_train)

print("LR:\n",LR)

yhead= lr.predict(x_test)
ytail= lr.predict([[2]])

print("yhead:\n",yhead,"\nytail:\n",ytail)


from sklearn.metrics import r2_score
tah=lr.predict(x)

rs= r2_score(y,tah)

print("başarlı tahmin oranı:\n",rs)

plt.scatter(x,y)
plt.plot(x,tah,color="red")

plt.xlabel("Tecrübe")
plt.ylabel("Maaş")
plt.show()

