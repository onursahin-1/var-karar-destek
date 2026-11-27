# İş Paketleri ve Başarı Ölçütleri

Toplam süre: 10 ay.

| İP | Ad | Ay | Kapsam | Başarı ölçütü |
|----|----|----|--------|---------------|
| İP-1 | Veri hazırlığı | 1 | SoccerNet-MVFoul → ortak JSON olay şeması; `group_id`'ye göre bölme | Doğrulayıcı %100 geçiş; 0 sızıntı; train 2916 / val 411 / test 301 |
| İP-2 | Temel model | 2–3 | VARS temel modelinin (`mvit_v2_s`) yeniden üretimi; yapılandırma tabanlı eğitim/değerlendirme | 3 tohumla (seed) tekrarlanabilir sonuç; makaledeki değerlere yakınlık |
| İP-3 | Çok açı ve belirsizlik | 4–5 | 1 / 2 / 3+ açı, birleştirme (fusion) karşılaştırması, sıcaklık ölçekleme | ECE düşüşü raporlandı; seçici tahminde kapsama ≥ %70 |
| İP-4 | Masaüstü uygulama | 6–7 | PySide6 çoklu video oynatıcı, temas hizalama, B/T/S kısayolları, inceleme ve etiketleme ekranları, olay günlüğü, zaman sıralı olay özeti, analiz paneli | 3 açının CPU'da analizi ≤ 5 sn |
| İP-5 | Kural modülü | 8 | Kural 12 + TFF metinlerinin parçalanması; retrieval ile madde önerisi | 50 çiftte top-3 isabet ≥ %80 |
| İP-6 | Bağımsız doğrulama | 9–10 | 30–50 bağımsız klip; bootstrap %95 GA; McNemar testi; kullanılabilirlik | SUS ≥ 68 (≥ 5 kullanıcı) |

## Karar çıktıları

- **Faul / faul değil** (tackling, standing tackle, handball vb.)
- **Sertlik**: kart yok / sarı / kırmızı
- **Kalibre güven** ve eşik altında **"inceleme gerekli"** uyarısı
- **Kural maddesi önerisi** (Kural 12 / TFF), top-3
