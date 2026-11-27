# Etiketler

Bu klasörde yalnızca **etiketler ve kaynak bilgisi** tutulur (JSON Lines, her satır bir pozisyon).
Videolar depoya girmez; yerelde `data/` altında durur.

| Dosya | İçerik |
|-------|--------|
| `internet_pozisyonlar.jsonl` | İnternetten toplanan pozisyonlar (`split: independent`). İP-6 bağımsız test adayıdır, **eğitimde kullanılmaz**. |

Satırları inceleme aracı (`faul-analizi`) yazar; şema: [`docs/veri-semasi.md`](../docs/veri-semasi.md).
Aynı dosyaya birden çok kişi yazıyorsa çakışmayı önlemek için herkes kendi dalında çalışıp PR açar.
