import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler as ss  #Standart Sklearn şöyle çalışıyor.

x= [1,2,3,4,5]
y= [1,8,27,64,125]

x1=plt.scatter(x,y)
x2=plt.plot(x,y)

plt.xlabel("Sayılar")
plt.ylabel("Sayılar Kuvveti")
plt.show()

data= pd.read_csv("C:/CSV/maaş.csv")
head=data.head()
tail=data.tail()
tecrube=data["Tecrübe"]
Iloc= data.iloc[:,0].values.reshape(-1,1)
print(head,"\n",tail,"\n",tecrube,"\n",Iloc)


# veriler seti eğitim ve test olarak bölmesi gerekiyor
x_train,x_test,y_train,y_test=tts(x,y, test_size= 0.3, random_state=5)

print(x_train,x_test,y_train,y_test)

#Normalizasyon formüllü:
x_norm=(x-np.min(x))/(np.max(x)-np.min(x))

print(x_norm)

sc = ss()  # Create an instance of StandardScaler
x_train1 = sc.fit_transform(np.array(x_train).reshape(-1, 1))
x_test1 = sc.transform(np.array(x_test).reshape(-1, 1))
y_train1 = sc.transform(np.array(y_train).reshape(-1, 1))
y_test1 = sc.transform(np.array(y_test).reshape(-1, 1))

print("x train:\n",x_train1,"\n","x test:\n", x_test1,"\n",
      "y train:\n",y_train1,"\n","y test:\n",y_test1)






