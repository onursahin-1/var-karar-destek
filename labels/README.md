# Etiketler

Bu klasörde yalnızca **etiketler ve kaynak bilgisi** tutulur (JSON Lines, her satır bir pozisyon).
Videolar depoya girmez; yerelde `data/` altında durur.

| Dosya | İçerik |
|-------|--------|
| `ek_olaylar.jsonl` | Uygulamayla (`faul-analizi`) MVFoul'un üstüne eklenen pozisyonlar. Herkes aynı dosyaya ekler. Varsayılan bölüm `train` (eğitim); SoccerNet-v2 klibinin maçı MVFoul'da başka bölümdeyse o bölüm. `split: independent` olanlar yalnızca bağımsız testtir. Rehber: [`docs/veri-ekleme.md`](../docs/veri-ekleme.md) |

Satırları inceleme aracı (`faul-analizi`) yazar; şema: [`docs/veri-semasi.md`](../docs/veri-semasi.md).
Herkes kendi dalında çalışıp küçük PR'lar açar. `.gitattributes`'taki `merge=union` sayesinde aynı anda eklenen satırlar birleşirken kaybolmaz.
