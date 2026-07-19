'''
Support Vector Regression (SVR):
Veriyi belirli bir hata payı içinde en iyi düzlemle tahmin eder
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split as tts
from sklearn.svm import SVR
svr=SVR( kernel= "rbf")
#kernel="linear","poly","rbf","sigmoid"
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()


data= pd.read_csv("C:/CSV/poly.csv")
head=data.head()
tail=data.tail()

print(head,"\n",tail)

x= data.iloc[:,0].values.reshape(-1,1)
y= data.iloc[:,1].values.reshape(-1,1)

x1=sc.fit_transform(x)
y1=sc.fit_transform(y)

tah=svr.fit(x1,y1)

from sklearn.metrics import r2_score
tah=svr.predict(x)

rs= r2_score(y,tah)

print("başarlı tahmin oranı:\n",rs)

plt.scatter(x1,y1,color="red")
plt.plot(x1,tah,color="blue")


plt.show()



