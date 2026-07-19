'''
Ridge ve lasso regresyonu analizleri arasındaki farklar: 

Ridge Regression:
- Amaç: Çoklu doğrusal regresyonda aşırı uyumu (overfitting) azaltmak için kullanılır.
- Yöntem: Modelin karmaşıklığını cezalandırmak için maliyet fonksiyonuna L2 regülarizasyon terimi ekler. Bu terim, katsayıların karelerinin toplamını içerir.
- Etki: Katsayıları sıfıra yaklaştırır ancak tam olarak sıfır yapmaz. Bu, tüm özelliklerin modelde kalmasını sağlar ancak etkilerini azaltır.

Lasso Regression:
- Amaç: Ridge regresyonuna benzer şekilde aşırı uyumu azaltmak ve aynı zamanda özellik seçimi (feature selection) yapmak için kullanılır.   
- Yöntem: Modelin karmaşıklığını cezalandırmak için maliyet fonksiyonuna L1 regülarizasyon terimi ekler. Bu terim, katsayıların mutlak değerlerinin toplamını içerir.
- Etki: Bazı katsayıları tam olarak sıfır yapar. Bu, ilgili özelliklerin modelden çıkarılmasına ve daha basit bir model elde edilmesine yol açar.

Elastic Net Regression:
- Amaç: Hem Ridge hem de Lasso regresyonunun avantajlarını birleştirmek. Aşırı uyumu azaltırken aynı zamanda özellik seçimi yapmak.
- Yöntem: Maliyet fonksiyonuna hem L1 (Lasso) hem de L2 (Ridge) regülarizasyon terimlerini ekler. Bu terimlerin ağırlığı bir parametre (l1_ratio) ile ayarlanır.
- Etki: Hem katsayıları sıfıra yaklaştırır hem de bazılarını tam olarak sıfır yaparak özellik seçimi yapar.

Kullanım Alanları:

- Ridge: Çok sayıda ilişkili özellik olduğunda veya tüm özelliklerin modelde kalması istendiğinde.
- Lasso: Özellik seçimi önemli olduğunda ve modelin daha yorumlanabilir olması istendiğinde (gereksiz özellikleri sıfırlar).
- Elastic Net: Hem özellik seçimi hem de grup etkisi (correlated features) önemli olduğunda.
- Genel: Regülarizasyon, modelin genellenebilirliğini artırarak yeni, görülmemiş verilere daha iyi performans göstermesini sağlar.
'''
'''

| Durum            | Eğitim Hatası | Test Hatası | Açıklama                    |
| ---------------- | ------------- | ----------- | --------------------------- |
| **Underfitting** | Yüksek ❌      | Yüksek ❌    | Model yeterince öğrenememiş |
| **Good fit**     | Düşük ✅       | Düşük ✅     | Model iyi genelleştiriyor   |
| **Overfitting**  | Çok düşük ✅   | Yüksek ❌    | Model ezberlemiş            |

Overfitting (Aşırı Öğrenme):Eğitim hatası → çok düşük ✅
                            Test hatası → yüksek ❌
                            veriance: yüksek/ bias: sıfır.=overfitting


Underfitting (Yetersiz Öğrenme):Eğitim hatası → yüksek ❌
                                 Test hatası → düşük ✅
                                 veriance: düşük/ bias: yüksek.=underfitting

best model (İyi Uyum):Eğitim hatası → düşük ✅
                     Test hatası → düşük ✅
                     veriance: düşük/ bias: düşük.=idel

                     
worst model(kötü uyum):Eğitim hatası → yüksek ❌
                    Test hatası → yüksek ❌
                        veriance: yüksek/ bias:yüksek.= wrong model


'''

'''
🔸 Çok basit model → yüksek bias, düşük variance
🔸 Çok karmaşık model → düşük bias, yüksek variance
🔸 En iyi model → bias ve variance dengede → minimum toplam hata ✅
'''
'''
Ridge Regresyon:
Lineer regresyonda aşırı öğrenmeyi önlemek için cezalandırma ekler (L2 normu).

Lasso Regresyon:
Gereksiz değişkenleri sıfırlayarak modelin basitleşmesini sağlar (L1 normu).

Elastic Net:
Ridge ve Lasso’nun birleşimidir — her iki cezayı da kullanır.
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

# 🔹 Veriyi oku
data = pd.read_csv("C:/CSV/rakemler.csv")

# 🔹 Bağımsız (x) ve bağımlı (y) değişkenleri seç
x = data.iloc[:, 1:2].values  # 2D array
y = data.iloc[:, 4].values    # 1D array

# 🔹 Ölçekleme (opsiyonel ama Ridge/Lasso için iyi olur)
sc = StandardScaler()
x_scaled = sc.fit_transform(x)

# 🔹 Modelleri oluştur
alpha_value = 1  # düzenleme gücü

L2 = Ridge(alpha=alpha_value)
L1 = Lasso(alpha=alpha_value)
E  = ElasticNet(alpha=alpha_value, l1_ratio=0.5)

# 🔹 Ridge Modeli
L2.fit(x_scaled, y)
y_pred_ridge = L2.predict(x_scaled)

plt.figure(figsize=(12,6), dpi=90)
plt.scatter(x, y, label="Gerçek Veriler", color="gray")
plt.plot(x, y_pred_ridge, color="red", linewidth=2, label="Ridge Tahmini")
plt.title("Ridge Regression")
plt.legend()
plt.show()

# 🔹 Lasso Modeli
L1.fit(x_scaled, y)
y_pred_lasso = L1.predict(x_scaled)

plt.figure(figsize=(12,6), dpi=90)
plt.scatter(x, y, label="Gerçek Veriler", color="gray")
plt.plot(x, y_pred_lasso, color="blue", linewidth=2, label="Lasso Tahmini")
plt.title("Lasso Regression")
plt.legend()
plt.show()

# 🔹 ElasticNet Modeli
E.fit(x_scaled, y)
y_pred_elastic = E.predict(x_scaled)

plt.figure(figsize=(12,6), dpi=90)
plt.scatter(x, y, label="Gerçek Veriler", color="gray")
plt.plot(x, y_pred_elastic, color="green", linewidth=2, label="ElasticNet Tahmini")
plt.title("ElasticNet Regression")
plt.legend()
plt.show()

# 🔹 Katsayılar
print("Ridge Katsayıları:", L2.coef_)
print("Lasso Katsayıları:", L1.coef_)
print("ElasticNet Katsayıları:", E.coef_)






