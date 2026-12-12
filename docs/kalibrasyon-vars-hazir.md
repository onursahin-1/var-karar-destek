# Kalibrasyon: vars_hazir

`python -m faul_analizi.uncertainty.kalibre` ile üretildi. Değerler doğrulama kümesinde seçildi, test kümesinde ölçüldü.

- Sıcaklık T = **1.5051**
- "İnceleme gerekli" eşiği (karar güveni) = **0.35** (doğrulamada kapsama ≥ %70)
- Tür eşiği (kapsam dışı / elle oynama uyarısı) = **0.351**

| Bölüm | n | NLL önce | NLL sonra | ECE önce | ECE sonra |
|---|---:|---:|---:|---:|---:|
| val | 321 | 1.2246 | 1.202 | 0.0859 | 0.0417 |
| test | 251 | 1.2763 | 1.2353 | 0.1154 | 0.0852 |

## Seçici tahmin (test, kalibre edilmiş güven)

| Eşik | Kapsama | Kabul | Doğruluk | BA | Faul/değil doğruluğu |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.988 | 248 | 0.363 | 0.361 | 0.690 |
| 0.35 ◀ | 0.873 | 219 | 0.370 | 0.369 | 0.699 |
| 0.40 | 0.514 | 129 | 0.349 | 0.412 | 0.705 |
| 0.45 | 0.235 | 59 | 0.339 | 0.354 | 0.661 |
| 0.50 | 0.108 | 27 | 0.259 | 0.452 | 0.704 |
| 0.55 | 0.044 | 11 | 0.182 | 0.500 | 0.727 |
| 0.60 | 0.008 | 2 | 0.000 | 0.000 | 1.000 |
| 0.65 | 0.004 | 1 | 0.000 | 0.000 | 1.000 |
| 0.70 | 0.004 | 1 | 0.000 | 0.000 | 1.000 |
| 0.75 | 0.004 | 1 | 0.000 | 0.000 | 1.000 |
| 0.80 | 0.000 | 0 | - | - | - |
| 0.85 | 0.000 | 0 | - | - | - |
| 0.90 | 0.000 | 0 | - | - | - |
| 0.95 | 0.000 | 0 | - | - | - |

## Elle oynama pozisyonları

MVFoul'da elle oynama işaretli ve VARS etiket kuralına uyan 5 olayın 0 tanesinde tür güveni eşiğin altında kaldı (kapsam dışı uyarısı). Karşılaştırma: doğrulamadaki tüm olaylarda bu oran %5.0.

## Yorum (12 Aralık 2026)

- Sıcaklık ölçekleme ECE'yi doğrulamada 0,086'dan 0,042'ye, testte 0,115'ten 0,085'e düşürdü.
- Bu modelde seçici tahmin işe yaramıyor: eşik yükseldikçe kabul edilenlerde doğruluk artmıyor. Güven, isabeti ayırt etmiyor. Eşik, eğitilmiş modelle yeniden seçilmeli.
- Tür eşiği elle oynamayı yakalamadı (5 olayda 0). Elle oynama için kullanıcının işaretlemesi (`elle_oynama=True`) şimdilik tek güvenilir yol.
