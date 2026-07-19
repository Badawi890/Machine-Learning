import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler as ss  #Standart Sklearn şöyle çalışıyor.
sc= ss()
from sklearn.linear_model import LinearRegression 
lr= LinearRegression()

data= pd.read_csv("C:/CSV/rakemler.csv")
head=data.head()
tail=data.tail()

print(head,"\n",tail)
x = data.iloc[:, 1:4].values  # 1, 2, 3. sütunlar (TV, radio, newspaper)
y = data.iloc[:, 4].values.reshape(-1, 1)  # hedef değişken (sales)


print("x:\n",x,"\ny:\n",y)

# veriler seti eğitim ve test olarak bölmesi gerekiyor
x_train,x_test,y_train,y_test=tts(x,y, test_size= 0.3, random_state=12)

print("x train:\n",x_train,"\n","x test:\n", x_test,"\n",
      "y train:\n",y_train,"\n","y test:\n",y_test)


lr.fit(x, y)
ytail = lr.predict([[70, 58, 11]])  # TV=70, Radio=58, Newspaper=11
print("Tahmini satış:", ytail)

print("Model feature sayısı:", lr.n_features_in_)

from sklearn.metrics import r2_score
tah=lr.predict(x)

rs= r2_score(y,tah)

print("başarlı tahmin oranı:\n",rs)

# from mpl_toolkits.mplot3d import Axes3D

# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')

# ax.scatter(x[:,0], x[:,1], y, color='blue')
# ax.set_xlabel('TV')
# ax.set_ylabel('Radio')
# ax.set_zlabel('Sales')
# plt.show()

plt.scatter(x[:,1], y, color='blue')   # 1. sütun (TV)
plt.xlabel("TV")
plt.ylabel("Satış")
plt.plot(x[:, 0],tah, color='red')
plt.show()