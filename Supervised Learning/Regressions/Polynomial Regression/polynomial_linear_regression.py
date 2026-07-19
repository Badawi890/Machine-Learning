'''
Polinomial Regresyon:
Doğrusal değil, eğrisel ilişkiyi modelleyebilir.
(Örnek: sıcaklıkla dondurma satışı parabolik artar.)

'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import PolynomialFeatures as Pf
pf= Pf(degree=5,include_bias=False)
from sklearn.linear_model import LinearRegression 
lr= LinearRegression()

data= pd.read_csv("C:/CSV/poly.csv")
head=data.head()
tail=data.tail()

print(head,"\n",tail)
x = data.iloc[:, 0].values.reshape(-1, 1) 
y = data.iloc[:, 1].values.reshape(-1, 1) 


print("x:\n",x,"\ny:\n",y)

x_train,x_test,y_train,y_test=tts(x,y, test_size= 0.3, random_state=12)

print("x train:\n",x_train,"\n","x test:\n", x_test,"\n",
      "y train:\n",y_train,"\n","y test:\n",y_test)


Lr=lr.fit(x,y)
print("Lr:\n",Lr)

xpl= pf.fit_transform(x)
print("xpl:\n",xpl)

lr2= LinearRegression()

Lr2=lr2.fit(xpl,y)
tah2=lr2.predict(xpl)

from sklearn.metrics import r2_score


rs= r2_score(y,tah2)

print("başarlı tahmin oranı:\n",rs)


plt.scatter(x,y)
plt.plot(x,lr.predict(x),color="red")
plt.plot(x,tah2,color="green")
plt.xlabel("zaman")
plt.ylabel("sıcaklık")
plt.title("Linear Regression")
plt.show()