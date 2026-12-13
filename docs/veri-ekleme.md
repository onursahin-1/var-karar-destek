# Veri ekleme rehberi

Bu rehber, SoccerNet-MVFoul verisinin üstüne **eğitim için** yeni pozisyon eklemek amacıyla herkesin aynı adımları izlemesini sağlar.

**Amaç:** Modelde az örneği olan konuları çoğaltmak. Her ekip üyesi bir konudan sorumludur, kendi pozisyonlarını ekler ve bir başkasının eklediklerini kontrol eder.

> **Durum:**
> - ✅ Bugün kullanılabilir.
> - 🔜 İlgili PR birleşince kullanılabilir.

---

## 1. Kim neyi ekliyor

| Kişi | Konu | MVFoul'da (eğitim) | Nereden bulunur | Hedef | Kontrol eden |
|---|---|---|---|---|---|
| Onur Şahin | Kırmızı kart, ikinci sarıdan kırmızı | 27 | SoccerNet-v2 `Red card` ve `Yellow->red card` damgaları | 40 | Onur Özcan |
| Meryem | Elle oynama | 24 | SoccerNet-v2 `Penalty` ve `Direct free-kick` damgaları (elle oynama olanlar ayıklanır), telifsiz videolar | 30–40 | Onur Şahin |
| Onur Özcan | İtme, yüksek ayak, kendini atma | 88 / 103 / 28 | SoccerNet-v2 `Foul` damgaları (bu türdekiler ayıklanır), telifsiz videolar | 30 | Meryem |
| Hepsi | Faul değil (en büyük dengesizlik, 7,7'ye 1) | 324 | Telifsiz videolar, ekip çekimi | 20–30 | Çapraz |

**Hedefin anlamı:** Bunlar ilk tur hedefleri. Konusu hızlı biten kişi "faul değil" konusuna geçer.

---

## 2. Hangi videoyu kullanabiliriz

| Kaynak | Uygulamada "Veri kaynağı" | "Kullanım" | Neden |
|---|---|---|---|
| SoccerNet-v2 maçları | SoccerNet-v2 | **Eğitim** (otomatik) | NDA kapsamında |
| Creative Commons lisanslı videolar (CC0, CC-BY, CC-BY-NC) | TFF / internet | **Eğitim** | Lisans buna izin veriyor |
| Ekip çekimleri (KVKK rızasıyla) | Ekip çekimi | **Eğitim** | Bizim görüntümüz |
| TFF, yayıncı ve lig görüntüleri (beIN, TRT vb.) | TFF / internet | **Test (bağımsız)** | Telifli; eğitimde kullanılmaz |
| Lisansı yazmayan YouTube videoları | — | **Kullanılmaz** | Lisans yoksa telifli sayılır |
| "ND" (türetme yok) lisanslı videolar | — | **Kullanılmaz** | Klip kesmek türetme sayılabilir |

**Telifsiz video nasıl bulunur:**
1. YouTube'da ara, **Filtreler → Özellikler → Creative Commons** seç.
2. Videonun açıklamasında lisansı kontrol et.
3. Bağlantıyı **Bağlantı** alanına, lisansı **Not** alanına yaz (ör. `lisans: CC-BY, kanal: …`).

**Kamuya açık ≠ telifsiz.** Emin değilsen o videoyu kullanma ya da "Test (bağımsız)" olarak ekle. Yeni bir kaynak türü eklemeden önce danışmana tek cümleyle teyit ettirin; kaynaklar TÜBİTAK etik beyanında yazılı.

---

## 3. Tek seferlik hazırlık

1. ✅ **Kurulum:** `pip install -e ".[dev,ml,app]"`, ardından `pytest -q`. Ayrıntılar README'de.
2. ✅ **Hugging Face erişimi:** MVFoul artık Hugging Face'ten iniyor, SoccerNet parolası yetmiyor.
   - İki sayfadan erişim iste; onay elle verilir, bir-iki gün sürebilir:
     - [SN-MVFouls-2024](https://huggingface.co/datasets/SoccerNet/SN-MVFouls-2024): MVFoul verisi
     - [SoccerNet_raw_HQ](https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ): klip kesmek için maç videoları
   - Durumu [ayarlar sayfasından](https://huggingface.co/settings/gated-repos) izle.
   - "Read" yetkili bir token oluştur ve terminalde `hf auth login` ile giriş yap (ya da `.env`'e `HF_TOKEN=` olarak yaz; `.env` git'e girmez). Token'ı kimseyle paylaşma.
3. ✅ **MVFoul verisi:** SoccerNet-v2 kliplerinin hangi bölüme gideceğini belirlemek için gerekli.
   ```bash
   python scripts/download_mvfoul.py
   python -m faul_analizi.data.convert_mvfoul
   ```
4. ✅ **SoccerNet-v2 aday listeleri** depoda hazır: `labels/adaylar/<konu>.csv` (kirmizi_kart, elle_oynama, faul). Yalnızca maç, yarı ve zaman var, video yok. **`mvfoul_yakin` sütunu `evet` olan satırları atla**; o pozisyon MVFoul'da zaten var. Sütunların anlamı: [`labels/adaylar/README.md`](../labels/adaylar/README.md).
5. ✅ **Maç videoları:** Ayrıca indirmen gerekmez; klip keserken `--indir` yalnızca o maçın o yarısını indirir (`data/SoccerNet/` altına).

---

## 4. Her pozisyon için adımlar

### 4.1 Klibi hazırla

- **SoccerNet-v2** ✅:
  ```bash
  python scripts/klip_kes.py --aday labels/adaylar/kirmizi_kart.csv --satir 12 --tekrar --indir
  ```
  - `--satir` 1'den başlar (başlık sayılmaz).
  - Çıktı `data/soccernet_v2/<maç>/<yarı>_<dk-sn>_aci1.mp4` olur (damganın 3 sn öncesi, 2 sn sonrası). `--tekrar` ile yayındaki tekrar görüntüleri `_aci2`, `_aci3` … olarak kesilir.
  - Klasörü ve adı değiştirme: uygulama maçı klasörden, denetim de yarı ve zamanı addan okur.
- **Telifsiz video veya ekip çekimi** ✅: Videoyu `data/` altına koy, ör. `data/internet/` ya da `data/ekip/`. Aynı pozisyonun açılarını `<ad>_aci1.mp4`, `<ad>_aci2.mp4` diye adlandırırsan uygulama hepsini birlikte açar.

### 4.2 Uygulamada aç ve işaretle ✅

```bash
faul-analizi
```

1. **Ctrl+O** ile klibi aç. Gerekirse **Açı ekle** ile başka açı ekle (en fazla 4 🔜 PR #62; şu an 3). Uygulamada tek klibi açınca aynı pozisyonun diğer açıları (`_aci2`, `_aci3` …) da açılır.
2. Her açıda **B** (başlangıç), **T** (temas) ve **S** (son) işaretle. Kareler arasında ← / → ile, Shift basılıyken 1 sn atlayarak ilerlenir.
3. **H** ile açıları temas anına hizala ve kontrol et.

**SoccerNet-v2 adaylarını sırayla izlemek için:** **Aday listesi aç…** ile `labels/adaylar/<konu>.csv` dosyasını seç. Klibi kesilmiş adaylar sırayla açılır:
- **Faul mü?** ve **Şiddet** hakemin kararıyla gelir. Şiddet, faulden sonraki 60 sn içinde aynı takıma gösterilen karttır.
- Maç bilgisi ve not da hazır gelir.
- Konun olan pozisyonda türü seç, faulün göründüğü **her açıda T** işaretle ve kaydet; uygulama sıradakine geçer. Değilse **PgDn** ile geç, **PgUp** ile geri dön.
- Kalınan yer hatırlanır; kaydedilmiş klipte "✓ bu klip kayıtlı" yazar.

### 4.3 Etiketi gir

| Alan | Nasıl doldurulur |
|---|---|
| **Faul mü?** | Hakem kararını değil, kurallara göre **doğru kararı** yaz. Emin değilsen **Belirsiz** seç. |
| **Müdahale türü** | Teması başlatan hareket: kayarak, ayakta, yüksek ayak, tutma, itme, dirsek, mücadele (omuz omuza), kendini atma, elle oynama |
| **Şiddet** | Faul değilse "kart yok / ihlal yok". Faulse: kart yok, sarı ya da kırmızı |
| **Veri kaynağı** | SoccerNet-v2 / TFF-internet / Ekip çekimi (bkz. §2) |
| **Kullanım** | Varsayılan **Eğitim**. Yalnızca TFF / yayıncı görüntülerinde **Test (bağımsız)** seç. SoccerNet-v2'de maç MVFoul'da testteyse uygulama klibi kendisi teste koyar ve bunu söyler. |
| **Maç, tarih, dakika, bağlantı** | SoccerNet-v2 dışındaki videolarda doldur. Bağlantı mutlaka yazılmalı. |
| **Etiketleyen** | Kendi adın; bir kez yazılınca hatırlanır |
| **Not** | Kural maddesi (ör. `12.1 elle oynama`, `12.3 kırmızı kart`), lisans, tartışmalı nokta |

**Etiket dosyası**: `labels/ek_olaylar.jsonl`. Herkes aynı dosyaya ekler; aynı anda eklenen satırlar birleşirken kaybolmaz.

Bitince **Ctrl+S** ile kaydet, **Ctrl+N** ile yeni pozisyona geç. Maç bilgisi korunur.

### 4.4 Denetle ve gönder ✅

```bash
python -m faul_analizi.data.denetim
git switch -c ip1/veri-<adin>-<konu>
git add labels/ek_olaylar.jsonl
git commit -m "data(labels): <konu> +N pozisyon"
git push -u origin HEAD
```

PR aç; otomatik testler denetimi tekrar çalıştırır. **Küçük ve sık PR açın** (5–10 pozisyon); kontrol eden kişi böylece hızlı ilerler.

---

## 5. Kontrol etme ve düzenleme ✅

1. Kontrol eden kişi PR'ı kendi bilgisayarına çeker ve uygulamada **Ctrl+E** (kayıtlı olayı aç) ile her pozisyonu açar.
2. Aynı fikirdeyse PR'ı onaylar.
3. Farklı düşünüyorsa PR'a yorum yazar. Ekleyen kişiyle birlikte karar verilir; pozisyon Ctrl+E ile açılıp düzeltilir ve kaydedilince aynı satır güncellenir.
4. Anlaşılamayan pozisyon **Belirsiz** olarak işaretlenir ve nota iki görüş de yazılır. Bu pozisyonlar atılmaz, "inceleme gerekli" testinde kullanılır.

---

## 6. Kurallar

- **Video, parola, token ve NDA'lı dosyalar asla commit edilmez.** Yalnızca `labels/` altındaki dosyalar commit edilir.
- **Aynı maçın pozisyonları hep aynı yerde kalır** (hepsi eğitim ya da hepsi test). Uygulama bunu kayıt sırasında, denetim de PR'da kontrol eder ✅.
- **Kopya eklemeyin.** Aynı maçta, aynı ana ±10 sn yakın bir MVFoul olayı zaten veride var demektir. Aday listesinde `mvfoul_yakin = evet` olan satırları atla. Denetim de bunu otomatik yakalar 🔜 (PR #63; MVFoul bilgisayarında indirili olmalı).
- **Telifli görüntü eğitime girmez** (bkz. §2).
- **Ekip çekimlerinde** her oyuncunun KVKK rıza formu çekimden **önce** alınır (#43).

---

## 7. Sık sorulanlar

**Aday listesindeki pozisyon aslında faul değilse?**
Yine ekle ve **Faul değil** olarak işaretle. Bu örneklere en çok ihtiyacımız var.

**Tek açı yeterli mi?**
Evet. Tekrar görüntüsü varsa eklemek değeri artırır.

**Eklediğim veri eğitime ne zaman girer?**
Hemen ✅. Eğitim `ek_olaylar.jsonl` dosyasındaki `train` olaylarını MVFoul'un üstüne ekliyor (#39). Bir sonraki tam eğitimde kullanılacak.

**SoccerNet-v2 klibini kaydedemiyorum, "MVFoul verisi bulunamadı" diyor.**
MVFoul indirilip dönüştürülmeden maçın hangi bölümde olduğu bilinemez. §3'teki 2. ve 3. adımları yap.
