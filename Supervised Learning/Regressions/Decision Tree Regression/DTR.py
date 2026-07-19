'''
Decision Tree Regression:
Veriyi “if–else” kurallarıyla parçalara ayırıp ortalama tahmin yapar.
'''
# karar ağacı:
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
dt=DecisionTreeRegressor()

data=pd.read_csv("C:/CSV/bilet.csv")
x=data.iloc[:,0].values.reshape(-1,1)
y=data.iloc[:,1].values.reshape(-1,1)

dt.fit(x,y)
dt.predict([[3.51]])
print(dt.predict([[3.51]]))

yhead= dt.predict(x)

from sklearn.metrics import r2_score
rs= r2_score(y,yhead)

print("başarlı tahmin oranı:\n",rs)


plt.scatter(x,y,color='red')
plt.plot(x,yhead,color='green')
plt.xlabel("Tribun")
plt.ylabel("Ücret")
plt.title("Decision Tree Regressor")
plt.show()  



x1= np.arange(min(x),max(x),0.01).reshape(-1,1)
y1=dt.predict(x1)
plt.scatter(x,y,color='red')
plt.plot(x1,y1,color='green')
plt.xlabel("Tribun")
plt.ylabel("Ücret (TL)")
plt.title("Decision Tree Regressor (Tahmin)")
plt.show()
