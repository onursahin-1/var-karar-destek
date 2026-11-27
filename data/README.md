# data/

Bu klasör **git tarafından yok sayılır** (yalnızca bu dosya ve `.gitkeep` izlenir).

## Lisans / NDA

SoccerNet-MVFoul veri kümesi, SoccerNet NDA formu imzalandıktan sonra verilen
parola ile indirilir. Parolayı `.env` dosyasına `SOCCERNET_PASSWORD=` olarak
yazın. **Parola, video veya NDA belgesi asla commit edilmez.**

## Beklenen yapı

```
data/
├── mvfoul/              # SoccerNet-MVFoul ham verisi
│   ├── train/action_0/clip_0.mp4 ...
│   ├── valid/
│   ├── test/
│   └── */annotations.json
├── events/              # ortak şemaya dönüştürülmüş olaylar
│   ├── train.jsonl      # 2916 olay
│   ├── val.jsonl        # 411 olay
│   └── test.jsonl       # 301 olay
├── independent/         # İP-6 bağımsız doğrulama klipleri (30-50)
└── rules/               # Kural 12 / TFF metin parçaları
```

Yol değişikliği için `.env` içindeki `DATA_DIR` değişkenini kullanın.
