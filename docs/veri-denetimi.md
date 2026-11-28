# Veri denetimi (#6)

Üretmek için: `python -m faul_analizi.data.denetim --data-dir data --rapor docs/veri-denetimi.md`

Çalıştırıldı: 28 Kasım 2026, onur'un bilgisayarı (MVFoul 224p + `labels/`).

**Sonuç: GEÇTİ**

- Olay: 3630, şemaya uyan: 3630 (%100.0)
- Bölümler: independent 2, test 301, train 2916, val 411
- Kaynaklar: internet 2, mvfoul 3628

| Dosya | Olay |
|---|---|
| `data/processed/mvfoul/train.jsonl` | 2916 |
| `data/processed/mvfoul/val.jsonl` | 411 |
| `data/processed/mvfoul/test.jsonl` | 301 |
| `labels/internet_pozisyonlar.jsonl` | 2 |

## Denetimler

| Denetim | Sonuç |
|---|---|
| Geçerli JSON | ✓ 0 |
| Şemaya uygunluk | ✓ 0 |
| Tekil event_id | ✓ 0 |
| Dosya adı – bölüm uyumu | ✓ 0 |
| Maç (group_id) sızıntısı | ✓ 0 |
| Video yolu sızıntısı | ✓ 0 |
| Bağımsız setin ayrılığı | ✓ 0 |
| Videolar diskte (`data`) | ✓ 0 eksik |

## Uyarılar

- **sürüm** (2): `labels/internet_pozisyonlar.jsonl` iki olayı `schema_version 0.2.0` ile yazılmıştı.
  Olaylar 0.3.0 şemasına zaten uyduğu için bu PR'da sürüm alanı 0.3.0'a yükseltildi.
