# Model deneyleri: çalıştırma sırası (Onur Şahin, Aşama 2–3)

Bu belge yol haritasındaki model işlerinin komutlarını sırasıyla verir. Komutlar Windows
PowerShell içindir (macOS/Linux'ta `\` yerine `/`). Önce depo kökünde ortamı etkinleştir:

```powershell
cd C:\Users\onur-\source\var-karar-destek
git checkout develop; git pull
.\.venv\Scripts\Activate.ps1
pip install -e ".[ml,dev]"
pytest -q
```

Tüm çıktılar `outputs\` altına yazılır (git dışı). Raporlar `docs\` altına yazılır ve
depoya girer (yalnızca sayılar).

## 1. Hazır VARS ağırlıklarıyla eğitimsiz deneme (≈ 10 dk)

Held ve ark. (2023) yayınlanmış ağırlıkları: sn-mvfoul README'deki Google Drive klasörü
(<https://drive.google.com/drive/folders/1N0Lv-lcpW8w34_iySc7pnlQ6eFMSDvXn>), dosya
`14_model.pth.tar`. Tarayıcıdan indirip `data\agirliklar\vars\14_model.pth.tar` olarak koy
(`data\` git dışıdır).

```powershell
python -m faul_analizi.models.vars_orijinal --agirlik data\agirliklar\vars\14_model.pth.tar --cikti outputs\vars_hazir\model.pt
python -m faul_analizi.evaluation.degerlendir --checkpoint outputs\vars_hazir\model.pt --bolum test --rapor docs\vars-hazir-test.md
```

- Dönüştürücü, ağırlıkların mimariyle birebir uyduğunu denetler; uymazsa eksik/fazla
  katman adlarını yazar ve durur. "Güvenli kipte açılamadı" derse dosya resmi klasörden
  indirildiyse sona `--guvenli-degil` ekle.
- VARS modeli bizim temel modelden farklıdır (öznitelik 400 boyut, kendi açı birleştirmesi,
  kısa kenar 256'ya ölçekleyip 224 kırpma). Bunlar dönüştürülen dosyaya yazılır; ayrıca
  ayar gerekmez.

## 2. Müdahale alt kümesiyle eğitim (≈ 4 sa / tohum)

Alt küme dosyaları yoksa önce üret:
`python -m faul_analizi.data.dagilim --in-dir data\processed\mvfoul` (→ `alt_kumeler\mudahale_*.jsonl`).

Ek veri (`labels/ek_olaylar.jsonl`) varsa eğitim onu kendiliğinden ekler (`data.extra_events`).
Eklemeden önceki ve sonraki sayıları görmek için rapora `--ek labels\ek_olaylar.jsonl` ekle
(#39). Bağımsız test (`independent`) olayları ne sayılır ne eğitime girer.

```powershell
python -m faul_analizi.training.train --config configs\mudahale_vars.yaml --smoke
python -m faul_analizi.training.train --config configs\mudahale_vars.yaml --seeds 0
```

Aynı şey `--config configs\baseline_vars.yaml --alt-kume mudahale` ile de olur. Çıktı:
`outputs\vars_baseline_mvit_v2_s_mudahale\seed0\{best.pt,metrics.json}`. Müdahale
alt kümesinde eğitimde 1712, doğrulamada 248, testte 175 olay var (VARS etiket kuralından
önce).

Tam veriyle eğitim (`configs\baseline_vars.yaml`, 30 epoch × 3 tohum) ≈ 17 saattir; tek
tohumla başlamak için `--seeds 0`.

## 3. Kalibrasyon ve "inceleme gerekli" eşiği (≈ 10 dk)

Eğitilmiş her kontrol noktası için (hazır VARS dahil):

```powershell
python -m faul_analizi.uncertainty.kalibre --checkpoint outputs\vars_baseline_mvit_v2_s\seed0\best.pt --rapor docs\kalibrasyon.md
```

- Sıcaklık `T`, doğrulamada NLL'yi en aza indirecek şekilde seçilir; ECE önce/sonra yazılır.
- `threshold`: doğrulamada kapsama ≥ %70 olacak en yüksek güven eşiği (`--kapsama 0.8` ile
  değiştirilebilir). Altında kalan pozisyonlarda arayüz "inceleme gerekli" der.
- `action_threshold`: tür güveni doğrulamadaki olayların %5'inden düşükse pozisyon kapsam
  dışı sayılır (elle oynama olabilir) ve "inceleme gerekli + Kural 12.1" gösterilir.
- Üç değer kontrol noktasına yazılır; `Predictor.from_checkpoint` kendiliğinden kullanır.
  Model müdahale alt kümesinde eğitildiyse `--alt-kume mudahale` ekle.

## 4. 1 / 2 / 3+ açı karşılaştırması (≈ 15 dk)

```powershell
python -m faul_analizi.evaluation.degerlendir --checkpoint outputs\vars_baseline_mvit_v2_s\seed0\best.pt --aci-sayilari 1 2 3 0 --en-az-aci 3 --rapor docs\aci-karsilastirma.md
python -m faul_analizi.evaluation.degerlendir --checkpoint outputs\vars_baseline_mvit_v2_s\seed0\best.pt --aci-sayilari 1 2 0 --en-az-aci 2 --rapor docs\aci-karsilastirma-2.md
```

Karşılaştırma adil olsun diye her satırda aynı olaylar kullanılır (en az `--en-az-aci`
açısı olanlar); *k* satırında olayın ilk *k* açısı verilir, "tümü" bütün açılar. MVFoul'da
0. açı canlı yayın görüntüsüdür, diğerleri tekrar.

## 5. Elle oynama

Model elle oynama için eğitilmedi (MVFoul eğitiminde 24 örnek). İki yol var:

- Kullanıcı pozisyonu elle oynama olarak işaretlerse arayüz `Predictor.predict(...,
  elle_oynama=True)` çağırır; sonuç karar önerisi vermez, "inceleme gerekli" ve
  "Kural 12.1 › Topu elle oynama" gösterir.
- İşaret yoksa, tür güveni `action_threshold`'un altındaysa aynı uyarı karar önerisiyle
  birlikte gösterilir. `Tahmin.kural_tur` "handball" olur; kural önerisi (`rules.retrieval.oner`)
  elle oynama maddelerini getirir.
