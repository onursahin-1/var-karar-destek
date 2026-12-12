# Değerlendirme: vars_hazir (test)

`python -m faul_analizi.evaluation.degerlendir` ile üretildi.

Açı karşılaştırması: yalnızca en az 2 açısı olan olaylar; her satırda olayın ilk *k* açısı verildi (0. açı canlı yayın görüntüsü).

| Açı | n | BA faul+kart | %95 GA | BA tür | Lider tablosu | BA faul/değil |
|---|---:|---:|---|---:|---:|---:|
| 1 | 251 | 0.321 | 0.262–0.385 | 0.205 | 0.263 | 0.586 |
| 2 | 251 | 0.365 | 0.263–0.500 | 0.454 | 0.409 | 0.569 |
| tümü | 251 | 0.357 | 0.255–0.500 | 0.433 | 0.395 | 0.569 |

BA: dengeli doğruluk. Lider tablosu: iki BA'nın ortalaması (SoccerNet MVFoul ölçütü).

## Yorum (12 Aralık 2026)

- Testteki 251 olayın hepsinde en az 2 açı var; 301 olaydan 50'si VARS etiket kuralıyla (belirsiz, sınırda kart, türü boş) dışarıda kalıyor.
- Tek açıdan iki açıya geçince lider tablosu 0,263'ten 0,409'a, tür BA'sı 0,205'ten 0,454'e çıkıyor. İki açıdan tüm açılara geçmek ek kazanç getirmiyor.
- Güven aralıkları geniş (BA faul+kart 0,25–0,50); 2 açı ile tüm açılar arasındaki fark anlamlı değil.
