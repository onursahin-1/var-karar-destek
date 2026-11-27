# Mimari Taslağı

```
           ┌────────────────────── Masaüstü Uygulama (PySide6, app/) ─────────────────────┐
           │  Çoklu video oynatıcı (1–3 açı)  →  Temas hizalama (B / T / S işaretleri)    │
           │  İnceleme & etiketleme ekranları  ·  Olay günlüğü  ·  Zaman sıralı özet       │
           │                         Analiz paneli (karar + güven + kural)                 │
           └──────────────┬─────────────────────────────┬──────────────────────────────────┘
                          │ klipler + temas karesi       │ tahmin metni / eylem türü
                          ▼                              ▼
   data/ ──► models/ (VARS, mvit_v2_s, açı birleştirme) ──► uncertainty/ (sıcaklık, ECE, eşik)
                                                               │
                                                               ▼
                                              rules/ (Kural 12 / TFF retrieval, top-3)
                          evaluation/ (dengeli doğruluk, bootstrap GA, McNemar, SUS)
```

## Modüller

| Paket | Sorumluluk |
|-------|------------|
| `faul_analizi.data` | Ortak olay şeması, MVFoul dönüştürücü, sızıntı denetimi |
| `faul_analizi.models` | VARS temel modeli ve çok açılı varyantlar |
| `faul_analizi.uncertainty` | Sıcaklık ölçekleme, ECE, seçici tahmin |
| `faul_analizi.rules` | Kural metni parçalama ve madde önerisi |
| `faul_analizi.app` | PySide6 masaüstü arayüzü |
| `faul_analizi.evaluation` | Metrikler ve istatistiksel testler |

## İlkeler

- Tüm deneyler `configs/` altındaki YAML dosyalarından yürütülür.
- Ağır bağımlılıklar (torch, PySide6) isteğe bağlı ekstralardır; çekirdek paket onlarsız test edilir.
- Cihaz seçimi otomatik: CUDA → MPS → CPU.
