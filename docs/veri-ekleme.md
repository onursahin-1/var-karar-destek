# Veri ekleme rehberi

Bu rehber, SoccerNet-MVFoul verisinin üstüne yeni pozisyon eklemek için herkesin aynı adımları izlemesini sağlar.

**Amaç:** Modelde az örneği olan konuları çoğaltmak. Her ekip üyesi bir konudan sorumludur, kendi pozisyonlarını ekler ve bir başkasının eklediklerini kontrol eder.

> **Durum:** Bu rehberde ⏳ ile işaretli adımlar henüz hazır değildir; ilgili issue kapanınca kullanılabilir olur. ✅ ile işaretli adımlar bugün kullanılabilir.

---

## 1. Kim neyi ekliyor

| Kişi | Konu | MVFoul'da (eğitim) | Nereden bulunur | Hedef | Kontrol eden |
|---|---|---|---|---|---|
| Onur Şahin | Kırmızı kart, ikinci sarıdan kırmızı | 27 | SoccerNet-v2 `Red card`, `Yellow->red card` | 40 | Onur Özcan |
| Meryem | Elle oynama | 24 | SoccerNet-v2 `Penalty`, `Direct free-kick`. Elle oynama olanlar ayıklanır | 30–40 | Onur Şahin |
| Onur Özcan | İtme, yüksek ayak, kendini atma | 88 / 103 / 28 | SoccerNet-v2 `Foul`. Bu türdekiler ayıklanır | 30 | Meryem |
| Hepsi | Faul değil | 324 (7,7'ye 1 dengesizlik) | TFF VAR kayıtları (VAR'ın faulü iptal ettiği pozisyonlar), ekip çekimi | 20–30 | Çapraz |

**Hedefin anlamı:** Bunlar ilk tur hedefleri. Konusu hızlı biten kişi "faul değil" konusuna geçer.

---

## 2. Tek seferlik hazırlık

1. ✅ **Kurulum:** `pip install -e ".[dev,ml,app]"`. Ardından `pytest -q` çalıştırılır; tüm testler geçmeli. Ayrıntılı adımlar README'de.
2. ✅ **Parola:** `.env` dosyasına `SOCCERNET_PASSWORD=` satırıyla yazılır. Bu dosya depoya girmez.
3. ✅ **MVFoul verisi** (kopya ve split kontrolü için gerekli):
   ```bash
   python scripts/download_mvfoul.py --dry-run
   python scripts/download_mvfoul.py
   python -m faul_analizi.data.convert_mvfoul --mvfoul-root data/SoccerNet/mvfouls
   ```
4. ⏳ **SoccerNet-v2 etiketleri ve aday listeleri** (#42). Her konunun aday listesi depoda hazır olacak: `labels/adaylar/<konu>.csv`. Sütunlar: maç, yarı, zaman, etiket. Listede video yoktur, yalnızca zaman bilgisi vardır.
5. ⏳ **Maç videolarının indirilmesi** (#42). Herkes yalnızca kendi aday listesindeki maçları indirir. Videolar `data/SoccerNet/` altına iner.

---

## 3. Her pozisyon için adımlar

### 3.1 Klibi kes ⏳ (#42)

```bash
python scripts/klip_kes.py --aday labels/adaylar/kirmizi_kart.csv --satir 12
```

- Betik, maç videosundan damganın 3 sn öncesi ile 2 sn sonrası arasını keser.
- Çıktı: `data/soccernet_v2/<maç>/<yarı>_<dakika-saniye>.mp4`
- Aynı adlar herkesin bilgisayarında aynı oluşur.
- Yayında **tekrar görüntüsü** varsa, o da ayrıca kesilip ikinci açı olarak eklenir. SoccerNet-v2'de ayrı kamera yoktur. Tekrarlar çoğunlukla damgadan 10–40 sn sonra gelir.

**TFF / internet klipleri (✅ bugün kullanılabilir):** Videoyu kendin indir ve `data/internet/` altına koy. Bağlantıyı bir yere not et.

### 3.2 Uygulamada aç ve işaretle ✅

```bash
faul-analizi
```

1. **Ctrl+O** ile klibi aç. Tekrar görüntüsü varsa **Açı ekle** ile ekle. En fazla 3 açı açılabilir.
2. Her açıda **B** (başlangıç), **T** (temas) ve **S** (son) işaretle. Kareler arasında ← / → ile ilerlenir; Shift basılıyken 1 sn atlanır.
3. **H** tuşuyla açıları temas anına hizala, oynat ve kontrol et.

### 3.3 Etiketi gir

| Alan | Nasıl doldurulur |
|---|---|
| **Faul mü?** | Hakem kararını değil, kurallara göre **doğru kararı** yaz. Emin değilsen **Belirsiz** seç; uydurma. |
| **Müdahale türü** | Teması başlatan hareket. Kayarak (yerden), ayakta (ayakla, ayakta), yüksek ayak, tutma, itme, dirsek, mücadele (omuz omuza), kendini atma, elle oynama |
| **Şiddet** | Faul değilse "kart yok / ihlal yok". Faulse: kart yok, sarı ya da kırmızı |
| **Kaynak** ⏳ (#14) | `SoccerNet-v2` / `TFF-internet` / `Ekip çekimi`. SoccerNet-v2'de maç bilgisi ve split otomatik doldurulur |
| **Maç, tarih, dakika, bağlantı** | TFF / internet kliplerinde elle doldurulur |
| **Etiketleyen** | Kendi adın. Bir kez yazılınca hatırlanır |
| **Not** | Kural maddesi (ör. `12.1 elle oynama`, `12.3 kırmızı kart`) ve tartışmalı nokta |

**Etiket dosyası:** `labels/ek_olaylar.jsonl` ⏳ (#14). Herkes aynı dosyaya ekler, kişi başına ayrı dosya yoktur. O zamana kadar TFF klipleri `labels/internet_pozisyonlar.jsonl` dosyasına yazılır.

Bitince **Ctrl+S** ile kaydet, sonra **Ctrl+N** ile yeni pozisyona geç. Maç bilgisi korunur.

### 3.4 Denetle ve gönder ✅

```bash
python -m faul_analizi.data.denetim
git switch -c veri/<adin>-<konu>
git add labels/
git commit -m "data(labels): <konu> +N pozisyon"
git push -u origin HEAD
```

- Ardından PR açılır. CI denetimi tekrar çalıştırır.
- **Küçük ve sık PR açın:** 5–10 pozisyon yeterli. Böylece kontrol eden kişi hızlı ilerler.

---

## 4. Kontrol etme ve düzenleme

1. Kontrol eden kişi PR'daki her pozisyonu kendi bilgisayarında açar ⏳ (#14: kayıtlı olayı aç).
2. Aynı fikirdeyse PR'ı onaylar.
3. Farklı düşünüyorsa PR'a yorum yazar. Ekleyen kişi ile birlikte karar verilir ve olay araçta düzenlenir.
4. Anlaşılamayan pozisyon **Belirsiz** olarak işaretlenir ve nota iki görüş de yazılır. Bu pozisyonlar atılmaz; modelin "inceleme gerekli" demesini sınamak için kullanılır.

---

## 5. Kurallar

- **Video, parola ve NDA'lı dosyalar asla commit edilmez.** Yalnızca `labels/` altındaki dosyalar commit edilir.
- **Split'i elle değiştirmeyin.**
  - SoccerNet-v2 klibi, maçın MVFoul'daki split'ini alır; maç MVFoul'da yoksa `train` olur.
  - TFF / internet ve ekip çekimleri her zaman `independent` olur, yani yalnızca test için kullanılır.
- **Kopya eklemeyin.** Aynı maçta, aynı ana ±10 sn yakın bir MVFoul olayı varsa denetim hata verir ⏳ (#35). Bu olay zaten veride var demektir.
- **TFF klipleri eğitimde kullanılmaz.** Telif nedeniyle yalnızca test içindir.
- **Ekip çekimlerinde** her oyuncunun KVKK rıza formu çekimden **önce** alınır (#43).

---

## 6. Sık sorulanlar

**Aday listesindeki pozisyon aslında faul değilse ne yapmalı?**
Yine ekle ve **Faul değil** olarak işaretle. Bu tür örneklere en çok ihtiyacımız var.

**Açı sayısı tek kalırsa sorun olur mu?**
Hayır, 1 açı da geçerli. Tekrar görüntüsü varsa eklemek değeri artırır.

**Eklediğim veri eğitime ne zaman girer?**
Eğitim, `ek_olaylar.jsonl` dosyasını MVFoul'un üstüne ekleyerek okuyacak ⏳ (#39). Tam eğitim bu veriyle tekrar edilir.
