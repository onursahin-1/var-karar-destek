# Katkı Rehberi

## Dal modeli

| Dal | Amaç |
|-----|------|
| `main` | Korumalı; yalnızca `develop`'tan sürüm PR'larıyla güncellenir |
| `develop` | Entegrasyon dalı; tüm özellik PR'ları buraya açılır |
| `ip1/...` … `ip6/...` | İş paketi özellik dalları, ör. `ip1/mvfoul-donusturucu`, `ip4/coklu-oynatici` |
| `fix/...` | Hata düzeltmeleri, ör. `fix/windows-yol-ayirici` |
| `docs/...` | Yalnızca belge değişiklikleri |

```bash
git switch develop && git pull
git switch -c ip1/sema-dogrulayici
# ... değişiklikler ...
git push -u origin ip1/sema-dogrulayici
```

## Commit mesajları

[Conventional Commits](https://www.conventionalcommits.org/) biçimi; açıklama Türkçe olabilir.

```
feat(data): MVFoul dönüştürücüsü eklendi
fix(app): Windows'ta video yolu hatası giderildi
docs: kurulum adımları güncellendi
test(uncertainty): ECE testleri eklendi
```

Türler: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `ci`, `perf`.

## Pull request

1. PR'ı **`develop`** dalına açın (`main`'e doğrudan PR açılmaz).
2. PR şablonunu doldurun; ilgili issue'yu `Closes #n` ile bağlayın.
3. **En az bir** ekip üyesinin onayı gerekir; kendi PR'ınızı birleştirmeyin.
4. CI (ruff + pytest; Ubuntu, Windows, macOS) yeşil olmalıdır.
5. Birleştirmede "Squash and merge" tercih edilir.

## pre-commit

```bash
pre-commit install            # bir kez
pre-commit run --all-files    # elle çalıştırma
```

Kancalar: ruff, ruff-format, satır sonu/boşluk düzeltme, 5 MB üzeri dosya engeli,
özel anahtar tespiti.

## Platformlar arası kurallar (macOS + Windows)

- Yollar için her zaman `pathlib.Path` kullanın; `"data\\videos"` gibi ayırıcı yazmayın.
- Sabit kodlanmış mutlak yol (`C:\Users\...`, `/Users/...`) **yasaktır**; `DATA_DIR`
  ortam değişkenini (`.env`) veya yapılandırma dosyasını kullanın.
- Satır sonları **LF**'dir (`.gitattributes` zorlar). Windows'ta önerilen ayar:
  `git config --global core.autocrlf false`
- Dosyaları UTF-8 ile açın: `open(p, encoding="utf-8")`.
- Cihaz seçimi otomatik olmalı (CUDA → MPS → CPU); `"cuda"` sabit yazmayın.
- Kabuk betikleri için hem `scripts/*.sh` hem `scripts/*.ps1` sürümü sağlayın.

## Asla commit edilmeyenler

Video ve veri dosyaları, `.env`, SoccerNet parolası, NDA belgeleri, model ağırlıkları
(`*.pt`, `*.ckpt` …), deney çıktıları (`outputs/`, `runs/`, `wandb/`).
