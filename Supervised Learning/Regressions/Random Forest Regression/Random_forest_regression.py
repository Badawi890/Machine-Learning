'''
Random Forest Regression:
Birçok karar ağacının ortalamasını alarak daha kararlı sonuç verir.
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
rfr=RandomForestRegressor(n_estimators=550,random_state=14)
#n_estimators= ağaç sayısı.
#random_state= Rastgelelik kontrolü.

data=pd.read_csv("C:/CSV/bilet.csv")
x=data.iloc[:,0].values.reshape(-1,1)
y=data.iloc[:,1].values.reshape(-1,1)

rfr.fit(x,y)
y_pred=rfr.predict(x)

from sklearn.metrics import r2_score


rs= r2_score(y,y_pred)

print("başarlı tahmin oranı:\n",rs)

plt.scatter(x,y,color="red")
plt.plot(x,y_pred,color="blue")
plt.xlabel("Bilet Fiyatı")
plt.ylabel("Bilet Sırası")
plt.title("Random Forest Regression")
plt.show()





x1= np.arange(min(x),max(x),0.001).reshape(-1,1)
y1=rfr.predict(x1)
plt.scatter(x,y,color='red')
plt.plot(x1,y1,color='green')
plt.xlabel("Tribun")
plt.ylabel("Ücret (TL)")
plt.title("Random Forest Regressor (Tahmin)")
plt.show()







