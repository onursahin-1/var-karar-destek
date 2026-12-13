# Değerlendirme ölçütleri (#46)

Bu belge raporda kullanılan ölçütleri tanımlar: ne ölçer, nasıl hesaplanır, kodda nerede ve
nasıl yorumlanır. Formüller koddaki hesapla aynıdır.

## Hangi soruya hangi ölçüt

| Soru | Ölçüt | Kod |
|---|---|---|
| Model sınıfları ne kadar doğru ayırıyor? | Dengeli doğruluk (BA) | `evaluation.metrics.balanced_accuracy` |
| Yanlış alarm ve kaçırma birlikte nasıl? | F1 (sınıf başına, makro) | `evaluation.metrics.f1_per_class`, `macro_f1` |
| Az örnekli sınıf (kırmızı kart) ne durumda? | Duyarlılık, kesinlik | `evaluation.sinif.sinif_raporu` |
| Sonuç ne kadar kesin? | Bootstrap %95 güven aralığı | `evaluation.metrics.bootstrap_ci` |
| İki model arasındaki fark gerçek mi? | McNemar testi | `evaluation.metrics.mcnemar` |
| Güven puanına inanılır mı? | NLL, ECE | `uncertainty.calibration` |
| "İnceleme gerekli" ne sıklıkta çıkıyor, işe yarıyor mu? | Kapsama, kabul edilenlerde doğruluk | `uncertainty.calibration.selective_prediction` |
| Doğru kural maddesi öneriliyor mu? | Top-3 isabet | `rules.retrieval.degerlendir` |

## Neden yalnızca doğruluk yetmez

Doğruluk, doğru tahminlerin tüm tahminlere oranıdır. Veride fauller çok fazla: VARS etiket
kuralından sonra testteki 251 olayın 230'u faul, 21'i faul değil. Her pozisyona "faul" diyen bir
model hiçbir şey öğrenmeden şu sonucu alır:

| Ölçüt (faul / faul değil) | Hep "faul" diyen model |
|---|---:|
| Doğruluk | 0,916 |
| Dengeli doğruluk | 0,500 |
| Makro F1 | 0,478 |

Bu yüzden ana ölçüt dengeli doğruluktur; makro F1 yanında verilir, doğruluk tek başına verilmez.

## Temel kavramlar

Bir *c* sınıfı için:

- **DP** (doğru pozitif): *c* olan ve *c* denen olay sayısı
- **YP** (yanlış pozitif): *c* olmayan ama *c* denen olay sayısı
- **YN** (yanlış negatif): *c* olan ama başka sınıf denen olay sayısı

## Sınıflandırma ölçütleri

### Duyarlılık ve kesinlik

- Duyarlılık = DP / (DP + YN): gerçek *c* olaylarının ne kadarı yakalandı.
- Kesinlik = DP / (DP + YP): *c* denenlerin ne kadarı gerçekten *c*.

Kırmızı kart için ayrı raporlanır. Testte 5 kırmızı kart olduğundan tek bir olay duyarlılığı
0,20 değiştirir; sayı ve güven aralığı mutlaka birlikte yazılır.

### Dengeli doğruluk (BA)

Sınıf başına duyarlılıkların ağırlıksız ortalaması. Yalnızca gerçek etiketlerde görülen sınıflar
ortalamaya girer. Üç yerde kullanılır:

- **BA faul+kart**: 4 sınıf (faul değil; faul, kart yok; faul, sarı; faul, kırmızı)
- **BA tür**: 8 müdahale türü
- **BA faul/değil**: 4 sınıflı tahmin iki sınıfa indirilerek

Şans düzeyi 1 / sınıf sayısıdır: sırasıyla 0,25, 0,125 ve 0,50.

**Lider tablosu puanı** = (BA faul+kart + BA tür) / 2. En iyi epoch doğrulama kümesinde bu puanla
seçilir.

### F1

F1 = 2·DP / (2·DP + YP + YN), yani duyarlılık ile kesinliğin harmonik ortalaması. Dengeli
doğruluktan farkı, yanlış alarmları da cezalandırmasıdır.

- **Sınıf başına F1** her sınıfı ayrı gösterir.
- **Makro F1** sınıf F1'lerinin ağırlıksız ortalamasıdır.
- Hiç doğru tahmin edilmeyen sınıfın F1'i 0'dır.
- Raporda `labels` ile tüm sınıflar açıkça verilir. Verilmezse yalnızca gerçek ya da tahmin
  edilen etiketlerde görülen sınıflar sayılır ve iki modelin ortalaması farklı sınıflar üzerinden
  alınabilir.

## Belirsizlik ve karşılaştırma

### Bootstrap %95 güven aralığı

Test olayları yerine koyarak 2000 kez yeniden örneklenir, ölçüt her seferinde hesaplanır ve
sonuçların %2,5 ile %97,5 yüzdelikleri aralık olarak verilir (tohum 0). Raporda her ana ölçüt
güven aralığıyla yazılır.

Sınırı: olaylar bağımsız kabul edilir. Aynı maçtan gelen olaylar birbirine benzeyebileceği için
gerçek belirsizlik biraz daha büyük olabilir.

### McNemar testi

İki modeli **aynı** olaylarda karşılaştırır. Yalnızca birinin bildiği olaylar sayılır:

- *b*: A doğru, B yanlış
- *c*: A yanlış, B doğru

b + c < 25 ise kesin binom testi, değilse süreklilik düzeltmeli ki-kare kullanılır:
χ² = max(0, |b − c| − 1)² / (b + c), 1 serbestlik derecesi; b = c ise p = 1. p-değeri iki yönlüdür; p < 0,05 ise fark
anlamlı kabul edilir.

- b, c ve p birlikte yazılır.
- p ≥ 0,05 "iki model eşit" demek değildir, fark gösterilemedi demektir.
- Test doğruluk farkına bakar, dengeli doğruluk farkına değil. İkisi farklı yön gösterebilir.

## Güven ölçütleri

Güven, modelin en yüksek sınıf olasılığıdır.

- **Sıcaklık (T)**: model çıktıları T'ye bölünerek güven düzeltilir. T > 1 güveni düşürür. Tahmin
  edilen sınıf değişmez, dolayısıyla BA ve F1 de değişmez.
- **NLL**: doğru sınıfa verilen olasılığın negatif logaritmasının ortalaması. Düşük olan iyidir; T
  bunu en aza indirecek şekilde seçilir.
- **ECE**: tahminler güvene göre eşit genişlikte 15 gruba ayrılır. Her grupta doğruluk ile
  ortalama güven arasındaki fark alınır ve grup büyüklüğüyle ağırlıklı ortalaması hesaplanır. 0
  kusursuzdur. Düşük ECE modelin isabetli olduğunu değil, güveninin gerçekçi olduğunu gösterir.

### Seçici tahmin ("inceleme gerekli")

Güveni eşiğin altındaki olaylarda karar kullanıcıya bırakılır.

- **Kapsama** = kabul edilen olay / tüm olaylar. Hedef ≥ %70.
- **Kabul edilenlerde doğruluk**: eşik yükseldikçe artması beklenir. Artmıyorsa güven puanı
  doğruyu yanlıştan ayırmıyor demektir ve eşik işe yaramıyordur.

Kapsama tek başına başarı ölçütü değildir, iki değer birlikte raporlanır.

## Kural önerisi

**Top-3 isabet** = beklenen maddelerden en az biri ilk 3 öneride olan çift / tüm çiftler. Hedef 50
çiftte ≥ %80 (#18).

## Raporlama kuralları

1. Eşik, sıcaklık ve en iyi epoch **doğrulama** kümesinde seçilir; test yalnızca ölçmek içindir.
2. Her tabloda olay sayısı (n) ve %95 güven aralığı bulunur.
3. Model karşılaştırmaları aynı olaylar üzerinde yapılır.
4. 3 tohumlu deneyde ortalama ve standart sapma yazılır, en iyi tohum seçilip verilmez.
5. Bağımsız set (`independent`) sonuçları MVFoul testinden ayrı tabloda verilir.
