# rs-local-rag

**Sıfır bağımlılıklı (`0` dış crate, `#![forbid(unsafe_code)]`, sıfır Docker, sıfır C++) yerel hibrit dosya-içeriği arama motoru.**  
*Zero-dependency pure-Rust local hybrid file-content search combining Okapi BM25, signed feature-hashed dense embeddings (`D=512`), and Reciprocal Rank Fusion (RRF).*

Voidtools **Everything** dosya **adlarında** NTFS MFT üzerinden ışık hızında arama yapar; `rs-local-rag` ise seçtiğiniz kod ve not klasörlerinin **içeriğinde** satır aralıklı hibrit (tam sözcüksel + morfolojik/aksan-toleranslı vektör) arama yaparak bu boşluğu tamamlar.

---

## Hızlı Kurulum / Quick Install

1. **Taşınabilir ZIP (önerilen):** [Releases](https://github.com/herkunftrlx/rs-local-rag/releases) sayfasından `rs-local-rag-windows-x64.zip` dosyasını indirip çıkartın (`517.1 KiB` release ikili).
2. **Kaynak koddan (`cargo`):**
   ```powershell
   cargo install --git https://github.com/herkunftrlx/rs-local-rag
   ```

---

## Özellikler / Features

- **Hibrit arama (BM25 + Vektör + RRF):** Okapi BM25 (`k1=1.5, b=0.75`) kesin eşleşmeyi, `512` boyutlu L2-normalize işaretli özellik karması (kelime 1/2-gram + ASCII katlanmış gölge token + karakter 3/4/5-gram) Türkçe ek/aksan ve küçük yazım hatası toleransını sağlar; `RRF (k=60)` ikisini birleştirir.
- **Kod ve çok dilli farkındalık:** `camelCase`/`PascalCase` bölme, Türkçe (`İ`/`I` → `i`, `ç/ğ/ı/ö/ş/ü` katlama) ve Rusça (`Ё` → `е`) normalizasyonu, `# ` / `fn ` / `struct ` / `def ` / `class ` sınırlarını tercih eden satır aralıklı chunker (`1-indexed`).
- **Artımlı kalıcı ikili indeks (`RLRG v1`):** `mtime` ve dosya boyutu değişmeyen dosyaları yeniden işlemeden korur; silinen dosyaları düşürür; FNV-1a 64-bit checksum ile bozulmayı yakalar.
- **Tamamen çevrimdışı ve hafif:** `.git`, `target`, `node_modules`, `.venv`, `__pycache__`, ikili dosyalar ve `> 2 MiB` dosyalar otomatik atlanır.

---

## Doğrulanmış Canlı Ölçüm / Dogfood Benchmark

`guardrail-rs` + `guardrail-ml` + `rs-bpe-lab` (`46` gerçek dosya, `316` chunk, `994.3 KiB` ikili indeks):

- **İlk indeksleme:** `71.4 ms` (`added=46`)
- **Artımlı yeniden indeksleme:** `25.9 ms` (`unchanged=46, updated=0`)
- **Tek sorgu gecikmesi:** `0.16–0.25 ms` (tam dosya ve satır aralığı eşleşmeleri)
  - `"homoglyph spoofing"` → `guardrail-rs/src/inject.rs:814-848` (`0.19 ms`)
  - `"türkçe token fertility"` → `rs-bpe-lab/src/format.rs:107-133` (`0.25 ms`)
  - `"FNV-1a checksum"` → `guardrail-ml/trainer/model.py:70-103` (`0.17 ms`)
  - `"SSE redaction"` → `guardrail-rs/src/proxy.rs:486-516` (`0.16 ms`)
- **Sorgu hızı (`500` hibrit RRF iterasyonu):** **`0.142 ms/query` (`7,058 QPS`)**
- **Testler:** `8/8` birim testi geçer, `cargo clippy --all-targets -- -D warnings` uyarısız (`0`).
- **v0.1.1 düzeltmeleri:** Aynı saniye/aynı boyut düzenlemelerini yakalayan `mtime_nanos` izleme, UTF-8 olmayan atlanan dosyalar için `skipped_non_utf8` sayacı, `RLRG v1` sınır/boyut doğrulaması, Türkçe `İ`/aksan katlamalı snippet ortalama ve var olmayan yol / geçersiz flag / `--chunk-lines < 4` reddi.

> **Sınırlama notu:** Vektör katmanı yerel, sıfır-bağımlılıklı determinant karakter/kelime karma gömmesidir; ağır harici transformer/LLM embedding modellerinin eşanlamlı muhakemesi yerine hız, morfolojik benzerlik, yazım hatası toleransı ve sıfır çalışma zamanı maliyeti için tasarlanmıştır.

---

## Kullanım / Usage

```powershell
# Klasörleri indeksle (artımlı güncelleme)
.\rs-local-rag.exe index .\proje1 .\notlar --index .rs-local-rag.idx

# Hibrit, BM25 veya vektör sorgusu (metin veya JSON)
.\rs-local-rag.exe query "homoglyph spoofing" --index .rs-local-rag.idx --top-k 5
.\rs-local-rag.exe query "turkce token sikistirma" --mode vector --json

# Etkileşimli REPL (/mode, /top, /stats, /quit)
.\rs-local-rag.exe repl --index .rs-local-rag.idx

# İndeks istatistiği ve hız ölçümü
.\rs-local-rag.exe stats --index .rs-local-rag.idx
.\rs-local-rag.exe bench --index .rs-local-rag.idx --iters 500
```

## Lisans / License

[MIT](LICENSE)
