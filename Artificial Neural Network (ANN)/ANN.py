'''
Neural Network (Yapay Sinir Ağı):
İnsan beynine benzer katmanlı yapı; karmaşık ilişkileri öğrenebilir.
(Örnek: yüz tanıma, ses tanıma.)
'''
# Proje = Müşteri Kaybı Modellemesi:
import numpy as np , pandas as pd , tensorflow as tf
from sklearn.preprocessing import LabelEncoder , OneHotEncoder , StandardScaler
from sklearn.model_selection import train_test_split as tts
from sklearn.compose import ColumnTransformer 
from sklearn.metrics import confusion_matrix ,accuracy_score

oh=OneHotEncoder()
le=LabelEncoder()
ct=ColumnTransformer(transformers=[("encoder",oh,[1])],remainder="passthrough")# farklı sütünlar ayırmak için
sc=StandardScaler()
ann= tf.keras.models.Sequential()# bir sinir ağı varına için tanıtıyoruz.



data=pd.read_csv("C:/CSV/Churn_Modelling.csv")
head=data.head()

print(head)

x=data.iloc[:,3:-1].values
y=data.iloc[:,-1].values

x[:,2]= le.fit_transform(x[:,2])# erkekler 1 çeviriyor, kadınlar 0 çeviriyor.

x=np.array(ct.fit_transform(x))
print(x)

x_train,x_test,y_train,y_test= tts(x,y,test_size=0.2,random_state=0)

x_train= sc.fit_transform(x_train)
x_test= sc.transform(x_test)


ann.add(tf.keras.layers.Dense(units=6, activation="relu")) #Dense(): katman oluştumak için kullanıyor. units= nural sayısı.
ann.add(tf.keras.layers.Dense(units=1, activation="sigmoid"))
ann.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])

ann.fit(x_train,y_train,epochs=100)

y_pred= ann.predict(x_test)

y_pre=(y_pred>0.5)

cm=confusion_matrix(y_test,y_pre)

rs=accuracy_score(y_test,y_pre)

print("accuracy score:",rs,"\nmatix:\n",cm)









