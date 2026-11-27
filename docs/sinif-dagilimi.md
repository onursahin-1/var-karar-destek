# MVFoul sınıf dağılımı

Bu rapor `python -m faul_analizi.data.dagilim` ile üretilir; yalnızca sayılar içerir.
Kaynak: SoccerNet-MVFoul (224p), ortak olay şemasına dönüştürülmüş hâli.

## Öne çıkanlar

- Eğitimde faul / faul değil oranı yaklaşık 7.7 : 1. Model "faul" demeye yatkın olacaktır; sınıf ağırlığı veya dengeli örnekleme gerekir.
- VARS kuralıyla eğitimde kullanılabilen örnek: 2319 / 2916 (%79.5). Belirsiz, boş ve sınırda kartlı örnekler dışarıda kalır.
- 4 sınıflı VARS etiketinde en büyük / en küçük sınıf oranı (eğitim): 48.3.
- Kayarak müdahale: eğitimde 448, ayakta müdahale: 1264 pozisyon.
- Elle oynama: eğitimde 24 pozisyon; ayrı bir model için çok az; kural tabanlı ya da yalnızca değerlendirme amaçlı kullanılmalı.

## Tüm veri

### Faul kararı

| Sınıf | train | % | val | % | test | % |
|---|---:|---:|---:|---:|---:|---:|
| Faul | 2495 | 85.6 | 362 | 88.1 | 264 | 87.7 |
| Faul değil | 324 | 11.1 | 34 | 8.3 | 22 | 7.3 |
| Belirsiz | 97 | 3.3 | 15 | 3.6 | 15 | 5.0 |
| **Toplam** | **2916** | 100 | **411** | 100 | **301** | 100 |

### Kart / sertlik

| Sınıf | train | % | val | % | test | % |
|---|---:|---:|---:|---:|---:|---:|
| Yok (faul değil) | 324 | 11.1 | 34 | 8.3 | 22 | 7.3 |
| Kart yok | 1387 | 47.6 | 196 | 47.7 | 168 | 55.8 |
| Kart yok / sarı arası | 403 | 13.8 | 63 | 15.3 | 30 | 10.0 |
| Sarı | 687 | 23.6 | 104 | 25.3 | 68 | 22.6 |
| Sarı / kırmızı arası | 44 | 1.5 | 8 | 1.9 | 4 | 1.3 |
| Kırmızı | 27 | 0.9 | 3 | 0.7 | 5 | 1.7 |
| (boş) | 44 | 1.5 | 3 | 0.7 | 4 | 1.3 |
| **Toplam** | **2916** | 100 | **411** | 100 | **301** | 100 |

### Müdahale türü

| Sınıf | train | % | val | % | test | % |
|---|---:|---:|---:|---:|---:|---:|
| Kayarak müdahale | 448 | 15.4 | 80 | 19.5 | 48 | 15.9 |
| Ayakta müdahale | 1264 | 43.3 | 168 | 40.9 | 127 | 42.2 |
| Yüksek ayak | 103 | 3.5 | 18 | 4.4 | 9 | 3.0 |
| Tutma | 361 | 12.4 | 63 | 15.3 | 33 | 11.0 |
| İtme | 88 | 3.0 | 13 | 3.2 | 7 | 2.3 |
| Dirsek | 178 | 6.1 | 19 | 4.6 | 21 | 7.0 |
| İkili mücadele | 383 | 13.1 | 42 | 10.2 | 50 | 16.6 |
| Yapay düşme | 28 | 1.0 | 1 | 0.2 | 5 | 1.7 |
| (boş) | 63 | 2.2 | 7 | 1.7 | 1 | 0.3 |
| **Toplam** | **2916** | 100 | **411** | 100 | **301** | 100 |

### Açı sayısı

| Sınıf | train | % | val | % | test | % |
|---|---:|---:|---:|---:|---:|---:|
| 2 açı | 2241 | 76.9 | 292 | 71.0 | 212 | 70.4 |
| 3 açı | 561 | 19.2 | 90 | 21.9 | 74 | 24.6 |
| 4 açı | 114 | 3.9 | 29 | 7.1 | 15 | 5.0 |
| **Toplam** | **2916** | 100 | **411** | 100 | **301** | 100 |

## VARS eğitim etiketi

### Faul + kart (4 sınıf)

sn-mvfoul `data_loader` kuralı uygulanmış hâli (temel modelin gördüğü veri).

| Sınıf | train | % | val | % | test | % |
|---|---:|---:|---:|---:|---:|---:|
| Faul değil | 304 | 13.1 | 32 | 10.0 | 21 | 8.4 |
| Faul, kart yok | 1303 | 56.2 | 182 | 56.7 | 157 | 62.5 |
| Faul, sarı | 685 | 29.5 | 104 | 32.4 | 68 | 27.1 |
| Faul, kırmızı | 27 | 1.2 | 3 | 0.9 | 5 | 2.0 |
| **Toplam** | **2319** | 100 | **321** | 100 | **251** | 100 |

### Müdahale türü (VARS kuralı sonrası)

| Sınıf | train | % | val | % | test | % |
|---|---:|---:|---:|---:|---:|---:|
| Kayarak müdahale | 357 | 15.4 | 62 | 19.3 | 43 | 17.1 |
| Ayakta müdahale | 1038 | 44.8 | 132 | 41.1 | 107 | 42.6 |
| Yüksek ayak | 90 | 3.9 | 15 | 4.7 | 6 | 2.4 |
| Tutma | 273 | 11.8 | 50 | 15.6 | 28 | 11.2 |
| İtme | 73 | 3.1 | 12 | 3.7 | 5 | 2.0 |
| Dirsek | 124 | 5.3 | 14 | 4.4 | 11 | 4.4 |
| İkili mücadele | 336 | 14.5 | 35 | 10.9 | 46 | 18.3 |
| Yapay düşme | 28 | 1.2 | 1 | 0.3 | 5 | 2.0 |
| **Toplam** | **2319** | 100 | **321** | 100 | **251** | 100 |

## Alt kümeler

### Müdahale alt kümesi: faul kararı

Kayarak + ayakta müdahale. Dosya: `alt_kumeler/mudahale_<bölüm>.jsonl`.

| Sınıf | train | % | val | % | test | % |
|---|---:|---:|---:|---:|---:|---:|
| Faul | 1555 | 90.8 | 233 | 94.0 | 165 | 94.3 |
| Faul değil | 131 | 7.7 | 10 | 4.0 | 7 | 4.0 |
| Belirsiz | 26 | 1.5 | 5 | 2.0 | 3 | 1.7 |
| **Toplam** | **1712** | 100 | **248** | 100 | **175** | 100 |

### Müdahale alt kümesi: VARS etiketi

| Sınıf | train | % | val | % | test | % |
|---|---:|---:|---:|---:|---:|---:|
| Faul değil | 131 | 9.4 | 10 | 5.2 | 7 | 4.7 |
| Faul, kart yok | 788 | 56.5 | 116 | 59.8 | 96 | 64.0 |
| Faul, sarı | 456 | 32.7 | 66 | 34.0 | 45 | 30.0 |
| Faul, kırmızı | 20 | 1.4 | 2 | 1.0 | 2 | 1.3 |
| **Toplam** | **1395** | 100 | **194** | 100 | **150** | 100 |

### Elle oynama

Dosya: `alt_kumeler/elle_oynama_<bölüm>.jsonl`.

| Sınıf | train | % | val | % | test | % |
|---|---:|---:|---:|---:|---:|---:|
| evet | 24 | 0.8 | 1 | 0.2 | 6 | 2.0 |
| hayır | 2892 | 99.2 | 410 | 99.8 | 295 | 98.0 |
| **Toplam** | **2916** | 100 | **411** | 100 | **301** | 100 |

Not: test bölümünde elle oynama alanı boş olan 1 olay "hayır" satırına sayılmıştır.
