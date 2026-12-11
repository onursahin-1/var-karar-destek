# CPU çıkarım süresi (#15)

Hedef: 3 açılı bir pozisyonun analizi CPU'da **≤ 5 sn** (okuma + ön işleme + model).

Ölçüm betiği: `scripts/benchmark_cpu.py`. Model ağırlıkları süreyi etkilemediği için
eğitilmiş model olmadan da ölçülebilir (rastgele ağırlıklı aynı mvit_v2_s modeli).
Video verilmezse sentetik H.264 videolar üretilir.

```bash
python scripts/benchmark_cpu.py                      # 3 açı, 720p, 6 sn
python scripts/benchmark_cpu.py --height 1080
python scripts/benchmark_cpu.py --videos a.mp4 b.mp4 c.mp4 --contact 75
python scripts/benchmark_cpu.py --checkpoint outputs/vars_baseline_mvit_v2_s/seed0/best.pt
```

## Nasıl çalışıyor

- `faul_analizi.inference.predictor.Predictor`: 1–4 açı videosu + temas karesi →
  faul/kart olasılıkları, müdahale türü, güven, "inceleme gerekli" işareti, Türkçe özet.
- Her açıdan yalnızca temas karesinin 12 öncesi–12 sonrası okunur (`read_window`);
  uzun yayın kliplerinde video baştan çözülmez, yakın anahtar kareye atlanır.
- Ön işleme eğitimle aynı fonksiyondur (`preprocess_clip`), aralarında fark oluşmaz.
- Kalibrasyon sıcaklığı (#12) kontrol noktasına `temperature` olarak yazılırsa kullanılır.

## Hedef donanım: onur'un bilgisayarı (28 Kasım 2026)

Intel Core i7-13620H (10 çekirdek), torch 2.11.0+cu128, CPU'da, 3 açı, 5 ölçümün ortancası:

| Senaryo | Okuma | Ön işleme | Model | Toplam | Hedef |
|---|---|---|---|---|---|
| Gerçek MVFoul klipleri (test/action_2, temas 75) | 0,08 | 0,02 | 1,65 | **1,75 sn** | geçti |
| 720p sentetik, 10 iş parçacığı | 0,54 | 0,08 | 1,69 | **2,31 sn** | geçti |
| 1080p sentetik, 10 iş parçacığı | 1,04 | 0,16 | 1,79 | **3,00 sn** | geçti |
| 720p sentetik, 4 iş parçacığı | 0,48 | 0,12 | 1,93 | **2,54 sn** | geçti |

- Hedefin yaklaşık yarısında kalıyor; 4 iş parçacığına düşünce de geçiyor.
- 720p → 1080p farkı neredeyse tamamen video okumasından; model süresi değişmiyor.
- 4 iş parçacıklı ölçümde ilk iki tekrar daha yavaştı (model ~2,9 sn), sonra 1,9 sn'de
  sabitlendi (ısınma etkisi). Uygulama açılışta bir ısınma çıkarımı yapmalı.

## Meryem'in Mac'i: Apple M4 Pro (11 Aralık 2026)

Apple M4 Pro (14 çekirdek: 10 performans + 4 verimlilik), 24 GB, macOS, torch 2.15.0, CPU'da (MPS kapalı),
3 açı, 5 ölçümün ortancası:

| Senaryo | Okuma | Ön işleme | Model | Toplam | Hedef |
|---|---|---|---|---|---|
| Gerçek MVFoul klipleri (test/action_2, temas 75) | 0,03 | 0,01 | 1,14 | **1,18 sn** | geçti |
| 720p sentetik, 10 iş parçacığı | 0,29 | 0,07 | 1,10 | **1,46 sn** | geçti |
| 1080p sentetik, 10 iş parçacığı | 0,65 | 0,11 | 1,12 | **1,88 sn** | geçti |
| 720p sentetik, 4 iş parçacığı | 0,30 | 0,07 | 1,25 | **1,61 sn** | geçti |

- Apple Silicon'da hedef rahat tutuyor; i7-13620H'ye göre (1,75 sn) yaklaşık %30 daha hızlı.
- Model süresi 4 iş parçacığına düşünce yalnızca ~0,15 sn artıyor.
- 1080p'deki fark yine video okumasından geliyor.

## İlk ölçüm: bulut sanal makinesi (28 Kasım 2026)

4 çekirdekli x86_64 sanal makine, torch 2.15 (CPU), 3 açı, 3 ölçümün ortancası:

| Senaryo | Okuma | Ön işleme | Model | Toplam | Hedef |
|---|---|---|---|---|---|
| 720p, 6 sn video | 0,55 | 0,26 | 2,29 | **3,06 sn** | geçti |
| 1080p, 6 sn video | 1,27 | 0,56 | 2,38 | **4,18 sn** | geçti |
| 720p, 30 sn video, temas 600. karede | 0,64 | 0,26 | 2,59 | **3,54 sn** | geçti |
| 720p, int8 nicemleme | 0,58 | 0,29 | 2,18 | **3,06 sn** | geçti (kazanç yok) |
| 720p, yalnızca 2 iş parçacığı | 0,62 | 0,45 | 4,00 | **5,01 sn** | sınırda |

Sonuçlar:

- 4 çekirdekte hedef rahat tutuyor; sürenin ~%75'i model.
- 2 çekirdekte sınırda: eski / zayıf dizüstü bilgisayarlarda hedef tutmayabilir.
- int8 dinamik nicemleme bu modelde hız kazandırmadı (dikkat katmanları nicemlenmiyor).
- 1080p'de okuma süresi ikiye katlanıyor; uygulama videoyu 720p'ye düşürerek açabilir.

## Sıradaki ölçümler

- [x] onur'un bilgisayarı (i7-13620H) — asıl hedef donanım
- [x] Ekipteki bir Mac (Apple Silicon, M4 Pro)
- [x] Gerçek MVFoul klipleriyle
- [ ] Eğitilmiş modelle (`--checkpoint`) ve TFF klipleriyle
