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

- [ ] onur'un bilgisayarı (i7-13620H) — asıl hedef donanım
- [ ] Ekipteki bir Mac (Apple Silicon)
- [ ] Eğitilmiş modelle (`--checkpoint`) ve gerçek MVFoul / TFF klipleriyle
