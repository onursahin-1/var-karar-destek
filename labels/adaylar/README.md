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
| `mvfoul_yakin` | Aynı maçta ±10 sn içinde (kart damgalarında 60 sn öncesinden 10 sn sonrasına kadar) MVFoul olayı varsa `evet`: **bu satırı atla**, MVFoul'da zaten var |
| `konum_ms` | Yarı videosundaki konum (ms) |
| `gorunurluk` | `visible` / `not shown` (olay yayında görünmüyor olabilir) |
| `takim` | `home` / `away` |
| `tekrarlar` | Damgaya bağlı tekrar görüntüleri, `baş-son` ms, `;` ile ayrılmış |

## Klip kesme

```bash
python scripts/klip_kes.py --aday labels/adaylar/kirmizi_kart.csv --satir 12 --tekrar --indir
```

`--satir` 1'den başlar (başlık satırı sayılmaz). Çıktı
`data/soccernet_v2/<maç>/<yarı>_<dk-sn>_aci1.mp4` (damga −3 / +2 sn); `--tekrar` ile tekrar
görüntüleri `_aci2`, `_aci3` olur. Videolar `data/SoccerNet/<maç>/<yarı>_720p.mkv` olarak
iner; Hugging Face'te `SoccerNet/SoccerNet_raw_HQ` erişim onayı ve `hf auth login` gerekir.
