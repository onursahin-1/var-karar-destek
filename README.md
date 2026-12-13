# Yapay Zekâ Destekli Faul Analizi: Hakem Karar Destek Yazılımı

Bir futbol pozisyonunun 1–3 kamera açısını temas anına hizalı biçimde oynatan;
**faul / faul değil** (tackling, standing tackle, handball vb.) ve **sertlik**
sınıflandırması yapan; **kalibre güven** üreten, eşik altında **"inceleme gerekli"**
uyarısı veren ve ilgili **Kural 12 / TFF** maddesini öneren masaüstü karar destek aracı.

Bitirme projesi ve TÜBİTAK 2209-A projesi — İstanbul Sağlık ve Teknoloji Üniversitesi,
Yazılım Mühendisliği.

## Hedefler

- SoccerNet-MVFoul verisini ortak bir JSON olay şemasına dönüştürmek (sızıntısız bölme)
- VARS temel modelini (`mvit_v2_s`) yeniden üretmek ve çok açılı birleştirmeyi karşılaştırmak
- Sıcaklık ölçekleme ile kalibre güven; seçici tahminde ≥ %70 kapsama
- PySide6 ile çoklu video oynatıcı, temas hizalama ve analiz paneli (3 açı CPU'da ≤ 5 sn)
- Kural metinlerinden madde önerisi (top-3 ≥ %80)
- Bağımsız kliplerle doğrulama ve kullanılabilirlik testi (SUS ≥ 68)

## Klasör yapısı

```
var-karar-destek/
├── src/faul_analizi/
│   ├── data/          # İP-1: şema, dönüştürücü, sızıntı denetimi
│   ├── models/        # İP-2: VARS temel modeli
│   ├── uncertainty/   # İP-3: kalibrasyon, ECE, seçici tahmin
│   ├── app/           # İP-4: PySide6 masaüstü uygulama
│   ├── rules/         # İP-5: Kural 12 / TFF retrieval
│   └── evaluation/    # İP-6: metrikler, bootstrap, McNemar
├── configs/           # Deney yapılandırmaları (YAML)
├── data/              # Veri (git'e girmez, bkz. data/README.md)
├── docs/              # İş paketleri, mimari, veri şeması
├── notebooks/         # Keşif not defterleri
├── scripts/           # Kurulum ve yardımcı betikler
└── tests/             # pytest testleri
```

## Hızlı kurulum

Gereksinim: **Python 3.11** ve Git.

### macOS

```bash
git clone https://github.com/onursahin-1/var-karar-destek.git && cd var-karar-destek
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pre-commit install
cp .env.example .env
```

Tek komutla: `bash scripts/setup_mac.sh`

### Windows (PowerShell)

```powershell
git clone https://github.com/onursahin-1/var-karar-destek.git; cd var-karar-destek
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
pre-commit install
Copy-Item .env.example .env
```

Tek komutla: `powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1`

> Betik çalıştırma engellenirse: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### PyTorch ve uygulama bağımlılıkları

```bash
pip install -e ".[ml,app]"
```

- **Windows + NVIDIA GPU:** CUDA'lı sürümü pytorch.org'daki komutla kurun, ör.
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
- **Apple Silicon (M1/M2/M3…):** standart wheel **MPS** desteğiyle gelir.
- **GPU yoksa:** CPU sürümü otomatik kullanılır.

Cihazı kontrol etmek için: `python scripts/benchmark_hardware.py`

### Doğrulama

```bash
ruff check .
pytest -q
```

## İnceleme aracı

Klipleri açıp B / T / S ile işaretlemek ve etiketlemek için:

```bash
pip install -e ".[app]"
faul-analizi                                  # Ctrl+O ile 1-3 açı seç
faul-analizi data/internet/aci1.mp4 data/internet/aci2.mp4
```

| Kısayol | İşlev |
|---------|-------|
| Boşluk | Oynat / duraklat |
| ← / → | Bir kare geri / ileri (Shift ile 1 sn) |
| 1 / 2 / 3 | Açı seç |
| B / T / S | Seçili açıda başlangıç / temas / son |
| H | Açıları temas anına hizala |
| Ctrl+S / Ctrl+N | Kaydet / yeni pozisyon |
| Ctrl+E | Kayıtlı olayı aç ve düzenle |
| PgDn / PgUp | Aday listesinde sıradaki (geç) / önceki aday |

Kayıtlar `labels/ek_olaylar.jsonl` dosyasına eklenir (varsayılan: eğitim; Ctrl+E ile kayıtlı olay açılıp düzenlenir). Videoları `data/` altına koyun (SoccerNet-v2 klipleri `data/soccernet_v2/<maç>/`);
böylece dosyaya kişisel klasör yolu değil, `internet/klip.mp4` gibi göreli yol yazılır.

## Veri

- SoccerNet-MVFoul **NDA** imzalanmasını gerektirir; parola SoccerNet tarafından verilir.
- Parolayı **yalnızca** `.env` dosyasına yazın (`SOCCERNET_PASSWORD=`). `.env` git'e girmez;
  parola, video ve NDA belgesi **asla commit edilmez**.
- Tüm veri `data/` altına konur; bu klasör git tarafından yok sayılır. Ayrıntılar:
  [data/README.md](data/README.md), şema: [docs/veri-semasi.md](docs/veri-semasi.md).

## İş paketleri

| İP | Ad | Ay | Temel ölçüt |
|----|----|----|-------------|
| İP-1 | Veri hazırlığı | 1 | Doğrulayıcı %100, 0 sızıntı, 2916 / 411 / 301 |
| İP-2 | Temel model | 2–3 | VARS (`mvit_v2_s`) yeniden üretim, 3 tohum |
| İP-3 | Çok açı ve belirsizlik | 4–5 | Birleştirme karşılaştırması, ECE, kapsama ≥ %70 |
| İP-4 | Masaüstü uygulama | 6–7 | Çoklu oynatıcı, B/T/S, 3 açı CPU ≤ 5 sn |
| İP-5 | Kural modülü | 8 | Top-3 isabet ≥ %80 (50 çift) |
| İP-6 | Bağımsız doğrulama | 9–10 | Bootstrap %95 GA, McNemar, SUS ≥ 68 |

Ayrıntılar: [docs/is-paketleri.md](docs/is-paketleri.md) · Mimari: [docs/mimari.md](docs/mimari.md)

## Ekip

| Rol | Ad |
|-----|----|
| Öğrenci | Meryem Can |
| Öğrenci | Onur Şahin |
| Öğrenci | Onur Özcan |
| Danışman | Mehmet Kurt |

## Çalışma akışı

`main` korumalıdır; tüm geliştirme `develop` üzerinden PR ile ilerler. Dallar
`ip1/...`, `ip4/...`, `fix/...` biçiminde adlandırılır, her PR en az bir gözden
geçiren onayı ister. Ayrıntılar: [CONTRIBUTING.md](CONTRIBUTING.md).

## Lisans

[MIT](LICENSE)
