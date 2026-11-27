# Ortak Olay Şeması

Tanım: `src/faul_analizi/data/schema.py` (`EVENT_SCHEMA`, JSON Schema 2020-12).
Her satır bir olaydır (JSON Lines).

| Alan | Tür | Zorunlu | Açıklama |
|------|-----|---------|----------|
| `schema_version` | string | hayır | Şema sürümü (ör. `0.3.0`) |
| `event_id` | string | evet | Olayın benzersiz kimliği |
| `group_id` | string | evet | Sızıntı denetimi için grup (aynı maç/pozisyon). Bölme bu alana göre yapılır |
| `source` | string | evet | Veri kaynağı (`mvfoul`, `independent` …) |
| `split` | enum | evet | `train`, `val`, `test`, `independent` |
| `views` | dizi (1–4) | evet | Kamera açıları (MVFoul'da 2–4 açı) |
| `views[].view_id` | int | evet | Açı numarası (0 = ana yayın) |
| `views[].path` | string | evet | `DATA_DIR`'e göre göreli video yolu (POSIX ayırıcı `/`) |
| `views[].fps` | number | hayır | Kare hızı |
| `views[].start_frame` / `contact_frame` / `end_frame` | int | hayır | B / T / S işaretleri |
| `views[].camera_type` | string | hayır | Kamera türü (MVFoul `Camera type`) |
| `views[].replay_speed` | number | hayır | Tekrar hızı (1.0 = normal) |
| `label.offence` | enum | evet | `offence`, `no_offence`, `between` |
| `label.action` | enum | hayır | `tackling`, `standing_tackling`, `high_leg`, `holding`, `pushing`, `elbowing`, `challenge`, `dive`, `handball` |
| `label.severity` | enum | hayır | `none`, `no_card`, `borderline_no_yellow`, `yellow`, `borderline_yellow_red`, `red` |
| `label.handball` | bool | hayır | Elle oynama var mı (ayrı ikili görev) |
| `source_info` | nesne | hayır | Kaynak bilgisi: `match`, `competition`, `date`, `minute`, `url` (internet klipleri için; video paylaşılmaz) |
| `annotator` | string | hayır | Etiketleyen kişi |
| `rule_refs` | string dizisi | hayır | İlgili kural maddeleri (ör. `IFAB_Law12_1`) |
| `notes` | string | hayır | Serbest not |

## Örnek

```json
{
  "schema_version": "0.1.0",
  "event_id": "train_0001",
  "group_id": "mvfoul_action_0",
  "source": "mvfoul",
  "split": "train",
  "views": [
    {"view_id": 0, "path": "mvfoul/train/action_0/clip_0.mp4", "fps": 25, "contact_frame": 75},
    {"view_id": 1, "path": "mvfoul/train/action_0/clip_1.mp4", "fps": 25}
  ],
  "label": {"offence": "offence", "action": "tackling", "severity": "yellow"}
}
```

## MVFoul dönüştürücüsü

```bash
python -m faul_analizi.data.convert_mvfoul --mvfoul-root data/SoccerNet/mvfouls
```

Çıktı `data/processed/mvfoul/{train,val,test}.jsonl` (git dışı). Eşleme:

| MVFoul | Ortak şema |
|---|---|
| `Offence`: Offence / No offence / Between / boş | `offence` / `no_offence` / `between` / `between` + `notes` |
| `Severity` 1.0 / 2.0 / 3.0 / 4.0 / 5.0 | `no_card` / `borderline_no_yellow` / `yellow` / `borderline_yellow_red` / `red` (faul değilse `none`) |
| `Action class` (8 sınıf) | küçük harf, alt çizgili; `Dont know` ise alan yazılmaz |
| `Handball` | `label.handball` |
| `Clips[i]` | `views[i]` (0 = canlı yayın), `fps` 25, `contact_frame` 75 |
| `UrlLocal` (maç) | `group_id` = `mvfoul_game_<maç>` |

VARS temel modeli `between`, boş ve sınırda (2.0 / 4.0) örnekleri eğitimden çıkarır; bu filtre
dönüştürücüde değil eğitim tarafında yapılır, böylece ham bilgi kaybolmaz.
