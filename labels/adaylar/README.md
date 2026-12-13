# SoccerNet-v2 aday listeleri (#42)

Konu başına, SoccerNet-v2 damgalarından çıkarılmış pozisyon adayları. Video yok, yalnızca
maç, yarı ve zaman var. Üretim: `python scripts/soccernet_v2_adaylar.py --indir`
(etiketler herkese açık `SoccerNet/SN-Labels` deposundan iner).

| Dosya | Damgalar | Sorumlu |
|---|---|---|
| `kirmizi_kart.csv` | `Red card`, `Yellow->red card` | Onur Şahin |
| `elle_oynama.csv` | `Penalty`, `Direct free-kick` (elle oynama olanlar ayıklanır) | Meryem |
| `faul.csv` | `Foul` (itme, yüksek ayak, kendini atma ayıklanır) | Onur Özcan |

## Sütunlar

| Sütun | Anlamı |
|---|---|
| `mac` | SoccerNet maç yolu (`lig/sezon/maç`), MVFoul `UrlLocal` ile aynı |
| `yari`, `zaman` | 1 / 2, yarı içinde `dk:sn` |
| `etiket` | SoccerNet-v2 damgası |
| `mvfoul_split` | Maç MVFoul'daysa bölümü (`train` / `val` / `test`); boşsa maç MVFoul'da yok |
| `mvfoul_yakin` | Aynı maçta ±10 sn içinde MVFoul olayı varsa `evet`: **bu satırı atla**, MVFoul'da zaten var |
| `konum_ms` | Yarı videosundaki konum (ms) |
| `gorunurluk` | `visible` / `not shown` (olay yayında görünmüyor olabilir) |
| `takim` | `home` / `away` |
| `tekrarlar` | Damgaya bağlı tekrar görüntüleri, `baş-son` ms, `;` ile ayrılmış |
| `vurus_ms` | Yalnızca `elle_oynama.csv`: vuruşun kullanıldığı an (ms) |

`elle_oynama.csv`'de `Penalty` ve `Direct free-kick` damgaları faulü değil **vuruşu** gösterir.
Bu yüzden `zaman`, `konum_ms`, `gorunurluk`, `tekrarlar` ve `mvfoul_yakin` vuruşa yol açan faule
göre yazılır: aynı yarıda vuruştan önceki 150 sn içindeki son `Foul` damgası, rakip takıma ait
olması şartıyla. `takim` vuruşu kullanan takımdır. Faul bulunamayan satırlarda `konum_ms` ile
`vurus_ms` aynıdır; faulü videoda elle aramak gerekir. Listede elle oynama olmayan fauller de
vardır, bunlar ayıklanır.

## Klip kesme

```bash
python scripts/klip_kes.py --aday labels/adaylar/kirmizi_kart.csv --satir 12 --tekrar --indir
```

`--satir` 1'den başlar (başlık satırı sayılmaz). Çıktı
`data/soccernet_v2/<maç>/<yarı>_<dk-sn>_aci1.mp4` (damga −3 / +2 sn); `--tekrar` ile tekrar
görüntüleri `_aci2`, `_aci3` olur. Videolar `data/SoccerNet/<maç>/<yarı>_720p.mkv` olarak
iner; Hugging Face'te `SoccerNet/SoccerNet_raw_HQ` erişim onayı ve `hf auth login` gerekir.
