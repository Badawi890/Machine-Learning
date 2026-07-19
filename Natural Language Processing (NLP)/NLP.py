'''
NPL(ENG): Natural Language Processing.
NPL(TÜR): doğal dil işleme.

NPL Amacı: Bilgisayar ile insanlar arasında iletişim sağlamak için oluşturmuş bir modelmedir;
Bir metin anlam çıkarmacağımız sağlar.

'''
# Kütüphaneleri yükle:
import numpy as np , pandas as pd , matplotlib.pyplot as plt , re ,nltk
from nltk.stem.porter import PorterStemmer # Kendi kükler indiriyor.
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split as tts
from sklearn.naive_bayes import GaussianNB , MultinomialNB
from sklearn.metrics import confusion_matrix , accuracy_score

gnb=GaussianNB()
cv= CountVectorizer(max_features=1000, stop_words='english')# 1000 kelimeye kadar özellik çıkarır
ps= PorterStemmer()

# Veri tanıtma:

data= pd.read_csv("C:/CSV/twitter.csv",encoding="latin1")

print(data.head())

# veriler  düzetmek:

data1= pd.concat([data.gender,data.description],axis=1)# pandas sütünler birleştirip ve  yeni veri set hazırlanıyor.

# veriler gereksi silmek :

data1.dropna(inplace=True)
data1.reset_index(drop=True,inplace=True)

data1= pd.concat([data.gender,data1.description],axis=1)
data1.gender=[1 if i=="female" else 0 for i in data1.gender]

print(data1.head(20))

# cümeler ve kelimeler düzenleme:

metin= re.sub("[^a-zA-Z]"," ", data1.description[0]) # gereksiz karekterler çıkarıyor.

print(metin)

harf= metin.lower()
bol= harf.split()

# NLKT:
stop= nltk.download("stopwords")
metin1=[ps.stem(i) for i in bol if not i in set(stopwords.words("english")) ]
metinson= " ".join(metin1)

listem = []
data1 = data1.dropna(subset=['description'])  # boş açıklamaları sil

for j in range(len(data1)):
    metin1 = re.sub("[^a-zA-Z]", " ", str(data1.description[j]))  # float'ları stringe çevir
    metin2 = metin1.lower()
    metin2 = metin2.split()
    metin2 = [ps.stem(i) for i in metin2 if not i in set(stopwords.words("english"))]
    metinson1 = " ".join(metin2)
    listem.append(metinson1)


# Hedef değişken
y = data1['gender'].values

# Eğitim / test bölümü
x_train_text, x_test_text, y_train, y_test = tts(listem, y, test_size=0.2, random_state=33)

# Vektörleştirme
cv = CountVectorizer(max_features=1000, stop_words='english')
x_train = cv.fit_transform(x_train_text).toarray()
x_test = cv.transform(x_test_text).toarray()

# Model
model = MultinomialNB()
model.fit(x_train, y_train)

# Tahmin
y_pred = model.predict(x_test)

# Sonuçlar
print("Doğruluk:", accuracy_score(y_test, y_pred))
print("Karmaşıklık matrisi:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

print("Tahminler:\n", y_pred)

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

'''
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
 açıklaması:


| Ölçüt                    | Anlamı                                                                    | Formül (kısaca)       |
| ------------------------ | ------------------------------------------------------------------------- | --------------------- |
| **Precision (Kesinlik)** | Modelin “pozitif” dediği örneklerin ne kadarının gerçekten pozitif olduğu | TP / (TP + FP)        |
| **Recall (Duyarlılık)**  | Gerçek pozitif örneklerin ne kadarını modelin doğru bulduğu               | TP / (TP + FN)        |
| **F1-score**             | Precision ve Recall’un dengesi (ortalaması)                               | 2 × (P × R) / (P + R) |
| **Support**              | Her sınıftan testte kaç tane örnek olduğu                                 | örnek sayısı          |


Açıklama:

Sınıf 0 için: Precision = %82, Recall = %90

Sınıf 1 için: Precision = %88, Recall = %80

Genel doğruluk (accuracy) = %85

macro avg = tüm sınıfların ortalaması

weighted avg = sınıf oranlarına göre ağırlıklı ortalama

🎯 Ne işe yarar?

Bu rapor, modelin:

Her sınıfı ne kadar iyi ayırt ettiğini,

Yanlış pozitif / yanlış negatif hataları dengeli yapıp yapmadığını,

Ve genel performansın tek bir doğruluk oranından daha derin analizini verir.

| Terim       | Basit açıklama                                |
| ----------- | --------------------------------------------- |
| `precision` | Modelin “Evet” dediği örneklerden kaçı doğru? |
| `recall`    | Gerçek “Evet” örneklerin kaçı yakalandı?      |
| `f1-score`  | Precision ve Recall’un dengesi                |
| `support`   | Her sınıftan test örneği sayısı               |


'''









