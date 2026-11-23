# FinTreX — BIST 100 Agentic Financial Analytics Harness

CSE-481 Mühendislik Ekonomisi dönem projesi (Akdeniz Üniversitesi, Dr. Alper Özcan). Teslim: **30.11.2026**.

Seçilmiş 30 BIST 100 hissesi için **eğitim amaçlı** bir finansal araştırma sistemi. Tek bir "al/sat" tahmin modeli değil:

> LLM yorumlar ve açıklar. Python araçları hesaplar. Harness kontrol eder. Backtest doğrular. Kanıt kaydedilir. Son kararı insan verir. Model yerel çalışır.

> ⚠️ Yalnızca eğitim ve araştırma içindir. Aracı kuruma bağlanmaz, emir göndermez, gerçek para yönetmez, yatırım tavsiyesi vermez. Final sistemde bulut yapay zekâ API'si (ChatGPT, Claude, Gemini…) **kullanılamaz**; model internetsiz, yerelde çalışmalıdır.

**Notlandırma:** Model canlı test edilecek. Önceden verilmeyen, örnek sorulara benzeyen ama farklı hisse, sektör ve tarihli sorular sorulacak. Ölçülenler: sayısal halüsinasyon, hatalı araç çağrısı, 10.09.2026 sonrası bilgi kullanımı, kanıtsız sonuç, izin verilen eylem seti dışına çıkma, tekrarlanabilirlik.

---

## 1. Durum

| Adım | İçerik | Durum |
|---|---|---|
| 1 | Fiyat verisi, indikatörler, teknik olaylar, destek/direnç, sektör göreli gücü, hafta günü örüntüleri, backtest | ✅ |
| 2 | Temel veriler: KAP'taki orijinal XBRL rakamları, açıklama zamanı, sektöre özel metrikler, iyileşen çeyrek, açıklama sonrası anormal getiri | ✅ |
| 3 | Makro (EVDS, TCMB, FRED), veri kalitesi ve risk kapısı, sermaye artırımı fiyat düzeltmeleri | ✅ |
| 4a | 15 MCP aracı ([tools.py](bist_harness/tools.py)) ve MCP sunucusu ([mcp_server.py](mcp_server.py)) | ✅ |
| 4b | Durum makinesi (17 adım ve araç izinleri), kanıt paketi, karar kaydı ve replay (SQLite), insan onayı | ⏳ Sırada |
| 4c | Haber katmanı (önerilen kaynak: KAP bildirimleri; onay bekliyor) ve konuşma katmanı (hocanın video listesi bekleniyor) | ⏳ |
| 4d | Strateji varyantları A–E (doküman 29. bölüm) | ⏳ |
| 5 | İnce ayar verisi (soru → araç çağrısı → araç çıktısı → açıklama), QLoRA, Ollama ile yerel çalıştırma | ⏳ |
| 6 | Harness deneyleri A–E, temel model ile ince ayarlı modelin karşılaştırması, raporlar, demo | ⏳ |

Otomatik testler: **46 test, hepsi geçiyor** (`python -m pytest -q`).

---

## 2. Hızlı başlangıç

Python **3.14** ile test edildi (Windows). Repoda veri anlık görüntüleri (snapshot) bulunduğu için analiz araçları internet gerektirmez.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q            # 46 test
python mcp_server.py           # MCP sunucusu (stdio)
```

Araçları doğrudan Python'dan çağırmak için:

```python
from bist_harness import tools as T

T.rank_sector_relative_strength(tickers=["BIMAS", "MGROS", "MAVI"], date="2026-09-10", windows=[20])
T.run_backtest({"type": "sector_catchup", "tickers": ["BIMAS", "MGROS", "MAVI"], "hold": 10},
               start="2024-01-01", end="2026-09-10")
T.test_weekday_pattern("THYAO", "MON-,TUE-,WED- => THU+,FRI+",
                       in_sample_start="2024-01-01", in_sample_end="2025-12-31",
                       out_sample_start="2026-01-01", out_sample_end="2026-09-10")
T.detect_reversal_events("ASELS", event="BB_LOWER_TOUCH", start="2024-01-01", end="2026-09-10")
T.calculate_fundamental_change("TUPRS", start="2024-01-01", end="2026-09-10")
T.get_macro_context(start="2024-01-01", end="2026-09-10", ticker="EREGL")
T.check_data_quality(tickers=["TUPRS"], needs_fundamentals=True)
```

Her araç düz bir `dict` döner (JSON'a çevrilebilir). Ortak alanlar: `tool`, `inputs`, `as_of`, `warnings`, hata durumunda `error`.

---

## 3. Mimari

```
Yerel LLM (Ollama, ince ayarlı)          ← soruyu anlar, araç seçer, kanıta dayalı açıklama yazar   [5. adım]
        │  araç çağrısı (JSON)
Harness: durum makinesi + izinler        ← sıra, izinli araçlar, kanıt paketi, risk kapısı,          [4b]
         + kanıt + karar kaydı              izin verilen eylemler, insan onayı, replay
        │  MCP (stdio)
mcp_server.py → bist_harness/tools.py    ← 15 deterministik araç; tüm sayıları bunlar hesaplar       ✅
        │
bist_harness/* analiz modülleri          ← indikatör, olay, sektör, örüntü, temel veri, makro, kalite ✅
        │
data/ (sabit anlık görüntü)              ← 10.09.2026'da kırpılmış; internet gerekmez               ✅
```

### Dosya yapısı

```
bist_harness/
  config.py        AS_OF, dönemler, maliyet senaryoları, sabitler
  data.py          Yahoo fiyatları, Parquet önbelleği, AS_OF kırpması, sermaye artırımı düzeltmesi, işlem takvimi
  indicators.py    SMA, EMA, KAMA, RSI, MACD, Bollinger, ATR, Supertrend, Ichimoku (pandas ile elle yazıldı)
  events.py        19 teknik olay türü, piyasa durumu etiketleri, ileri getiri, koşul karşılaştırması
  sr.py            Doğrulanmış pivotlardan destek/direnç seviyeleri ve dokunuşlar
  sector.py        Sektör göreli gücü, geride kalma, tarihsel yetişme çalışması (Türkçe sektör adı tanır)
  patterns.py      Hafta günü ve çok günlü örüntüler, örneklem içi/dışı, istatistiksel testler
  backtest.py      Olay tabanlı backtest, performans metrikleri
  strategies.py    Strateji tanımı (dict) → sinyaller → backtest
  kap.py           KAP ham verisinden rapor indeksi: yayın zamanı, olay günü, orijinal XBRL kalemleri
  fundamentals.py  Point-in-time temel metrikler, değişim, iyileşen çeyrek, açıklama sonrası getiri
  macro.py         Dolar/TL, Euro/TL, TÜFE, TCMB politika faizi, Fed; kur ile hisse ilişkisi
  quality.py       Veri kalitesi ve risk kapısı
  tools.py         15 MCP aracı (JSON giriş/çıkış)
config/
  universe.csv            30 ana hisse (role=core) ve 68 emsal hisse (role=peer), 19 sektör grubu
  corporate_actions.csv   Yahoo'nun düzeltmediği sermaye artırımları (oranlar KAP'tan)
data/
  raw/                    99 Parquet dosyası: hisse fiyatları ve XU100 (02.01.2023 – 10.09.2026, önbellek)
  fundamentals/           kap_reports.parquet (1.728 rapor, 98 hisse), kap_items.parquet (~1,2 milyon XBRL kalemi)
  macro/                  usdtry, eurtry, cpi_index, policy_rate, fed_upper, fed_lower
scripts/
  fetch_kap_financial_reports.py   Eksik hisselerin KAP raporlarını çekmek için (TRALT/TRMET/TRENJ böyle eklendi)
mcp_server.py             MCP sunucusu (mcp 2.x, stdio)
tests/                    46 test: look-ahead, formüller, temel veri, makro, kalite kapısı, MCP
```

---

## 4. Altın kurallar (her geliştirici için)

1. **Hiçbir bilgi 10.09.2026'dan sonrasından gelemez.** Fiyat, bilanço, makro ve haber dahil. Veri katmanı kırpar, `quality.scan_lookahead` her araç çıktısında bunu tarar. Yeni kod bu kontrolleri atlamamalı.
2. **t günündeki her değer sadece t ve öncesini kullanır.**
   - RSI dipleri ve pivotlar doğrulandıkları gün olay sayılır.
   - Ichimoku Chikou çizgisi geleceğe kaydırılmış haliyle kullanılmaz.
   - Bilançolar çeyrek sonuna göre değil, **KAP yayın zamanına** göre kullanılır.
3. **Eksik pencere istatistiğe girmez.** Kesimi aşan ileri getiri NaN (eksik) olur, sayılır ve uyarıyla raporlanır.
4. **Tüm sayıları araçlar üretir.** LLM sadece araç çıktısındaki sayıları kullanabilir.
5. **Araç adları dokümandaki 15 adla aynı kalır.** Yeni bir analiz eklemek gerekirse mevcut araca parametre olarak eklenir. Nedeni: final testi beklenen araç adlarını açıkça veriyor.
6. **Araç çıktıları küçük kalmalı.** Bir sorunun tüm araç çıktıları toplamda yaklaşık 3 bin token'ı geçmemeli, çünkü model küçük. Tablolar `{"columns": [...], "rows": [[...]]}` biçiminde.
7. **Metodoloji değişikliği öncesi ekip onayı alınır.** Aşağıdaki tanımların her biri bilinçli bir karar. Değiştirirsen testleri ve README'yi de güncelle.
8. **Her değişiklikten sonra `python -m pytest -q` çalıştır.** Look-ahead testleri (`tests/test_no_lookahead.py`) kesilmiş veriyle yeniden hesaplama yapar.

---

## 5. Veri

| Katman | Kaynak | Repoda | Yenileme |
|---|---|---|---|
| Fiyat, XU100 | Yahoo Finance (yfinance) | `data/raw/*.parquet` | Dosyayı silip aracı çağırmak yeterli (internet gerekir) |
| Temel veriler | **KAP**: orijinal XBRL rakamları ve yayın zamanı | `data/fundamentals/*.parquet` (türetilmiş) | `kap.build_kap_index("<kapdata klasörü>")`. Ham KAP verisi (~2,5 GB JSONL) **repoda değil**, proje sahibinde |
| Makro | EVDS (`evds3.tcmb.gov.tr/igmevdsms-dis/`), TCMB 1 hafta repo sayfası, FRED | `data/macro/*.parquet` | `macro.fetch_macro_snapshot()`; `.env` içinde `EVDS_API_KEY` gerekir |
| Sermaye artırımı düzeltmeleri | KAP bildirimleri | `config/corporate_actions.csv` | Elle; yeni bir sıçrama bulunursa KAP oranıyla eklenir |
| Haber | (önerilen) KAP bildirimleri | — | ⏳ |
| Konuşma/video | Hocanın onayladığı videolar | — | ⏳ |

- **`.env` hiçbir zaman commit edilmez** (`.gitignore`'da). İçinde tek satır olmalı: `EVDS_API_KEY=...`.
- **Fintables'ı neden asıl kaynak yapmadık?** Fintables rakamları sonradan enflasyonla yeniden ifade ediyor. TUPRS 2026/Ç2 rakamları 1,0557 katsayısıyla, yani 10.09.2026 sonrası enflasyonla şişirilmiş, bu da look-ahead demek. KAP'taki orijinal rakamlar ise açıklandıkları gün bilinen değerler. Fintables sadece çapraz kontrol için kullanıldı: TUPRS'un Net Borç/FAVÖK oranı 11 dönemde birebir aynı çıktı.
- **Fiyat verisi düzeltmeleri:**
  - Yahoo 6 sermaye artırımını düzeltmemişti, en önemlisi **CCOLA**: 01.08.2024'teki %1000 bedelsiz artırım −%91'lik sahte bir düşüş gibi görünüyordu. Bedelsiz artırımlar KAP'taki oranla, bedelli artırımlar teorik bölünme sonrası fiyatla (1 TL nominal) düzeltiliyor.
  - İşlem takvimi XU100'den değil, evrendeki hisselerin çoğunluğundan çıkarılıyor. Yahoo'nun XU100 serisinde 25 Aralık seansları eksik.

---

## 6. MCP araçları

| Araç | Ne döner | Final sorusu |
|---|---|---|
| `get_stock_history` | Fiyat özeti, dönem getirisi, son çubuklar, düzeltme uyarıları | — |
| `get_index_history` | XU100 özeti | — |
| `calculate_indicators` | Bir tarihteki indikatör değerleri ve durumları | 3 |
| `detect_reversal_events` | Olay günü ve epizod sayısı, 5 günlük başarı/başarısızlık, 1/3/5/10 günlük dönüş gücü, tekli ve birleşik koşullar, eksik pencereler | 3 |
| `find_support_resistance` | O tarihte bilinen seviyeler, dokunuş sayısı, güç | — |
| `rank_sector_relative_strength` | Emsal getirileri, sektör medyanı, geride kalma farkı, sıralama | 1 |
| `test_weekday_pattern` | Örneklem içi/dışı gerçekleşme, koşullu ve koşulsuz getiri, p-değerleri, maliyet sonrası getiri, karar etiketi | 2 |
| `get_fundamental_metrics` | KAP'tan point-in-time çeyreklik metrikler, yayın zamanı, olay günü | 4 |
| `calculate_fundamental_change` | Çeyreklik/yıllık değişim, **iyileşen çeyrek etiketi, açıklama sonrası anormal getiri (XU100 ve emsaller), grup karşılaştırması** | 4 |
| `get_macro_context` | Kur, TÜFE, politika faizi, Fed; `ticker` verilirse **kur ile hisse ilişkisi** | 5 |
| `get_news_events` | ⏳ Şimdilik `NOT_AVAILABLE` | — |
| `get_speech_features` | ⏳ Şimdilik `NOT_AVAILABLE` | — |
| `run_backtest` | 4 maliyet senaryosu, Sharpe, maksimum düşüş, kazanma oranı, XU100 farkı; `sector_catchup` için **isabet oranı, açığın kapanma oranı, yanlış pozitifler** | 1 |
| `check_data_quality` | PASS / PASS_WITH_WARNINGS / INVESTIGATE / ANALYSIS_UNSAFE / HARD_BLOCK | hepsi |
| `build_evidence_bundle` | ⏳ Harness'a bağlanacak | hepsi |

`run_backtest` strateji tipleri:
- `{"type": "technical_event", "tickers": [...], "event": "BB_LOWER_TOUCH", "condition": "RSI_LOCAL_LOW & VOLUME_HIGH", "hold": 5}`
- `{"type": "sector_catchup", "sector": "Perakende" | "tickers": [...], "window": 20, "lag_threshold": -0.05, "hold": 10}`
- `{"type": "weekday", "ticker": "THYAO", "pattern": "MON-,TUE-,WED- => THU+,FRI+"}`

Örüntü sözdizimi: `"MON-,TUE-,WED- => THU+,FRI+"` (hafta günü), `"DDD => UU"` (ardışık gün) veya hazır adlar (`THREE_DOWN_TWO_UP`, `POST_LARGE_DOWN`, …).

---

## 7. Metodoloji tanımları (ekip kararları)

### Zaman ve dönem
| Kavram | Tanım |
|---|---|
| Veri dönemi | 01.01.2024 – 10.09.2026; analiz tarihi `AS_OF` = 10.09.2026 |
| Isınma verisi | 2023 verisi sadece indikatörlerin ilk değerleri için kullanılır |
| İşlem takvimi | Evrendeki hisselerin en az yarısında işlem olan günler |

### Teknik ve sektör
| Kavram | Tanım |
|---|---|
| Geride kalma farkı | Hisse getirisi − sektör medyanı (medyana hisse dahil) |
| Geride kalan | Fark ≤ −5 puan |
| Güçlü sektör | Sektör medyanı > 0 **ve** ≥ XU100 |
| Yetişme başarısı | Sonraki 5/10/20 günde diğer emsallerin medyanını geçmek; "gap closed" = fark tamamen kapandı |
| Olay sayımı | Epizod: önceki 5 işlem gününde aynı olay yoksa yeni epizod. Gün ve epizod sayısı birlikte raporlanır |
| Dönüş başarısı | 5 işlem günü sonra fiyatın beklenen yönde olması |
| Hafta günü testi | Binom testi ve Welch t-testi, Bonferroni düzeltmesi; sonuç günleri dönem sınırını aşamaz |
| Backtest | Sinyal t kapanışında → giriş t+1 açılışında → çıkış t+hold kapanışında; aynı hissede aynı anda tek pozisyon |
| Maliyet (yön başına) | zero %0 · optimistic %0,05+%0,05 · **base %0,10 + %0,05 kayma** · pessimistic %0,20+%0,10 |

### Temel veri
| Kavram | Tanım |
|---|---|
| Olay günü | Rapor 18:00'den önce yayımlandıysa o işlem günü, sonra yayımlandıysa ertesi işlem günü |
| Açıklama sonrası getiri | Baz: yayından önceki son kapanış. h günlük getiri: olay günü + h − 1 kapanışı. Kesimi aşarsa eksik sayılır |
| FAVÖK | Brüt kâr − genel yönetim − pazarlama − Ar-Ge + amortisman |
| Son 12 ay (TTM) | Cari YTD + k × önceki yıl yıllık − önceki yılın aynı dönem YTD'si. k = TMS 29 katsayısı, raporların kendisinden çıkarılıyor |
| Yıllık büyüme | Aynı rapordaki önceki dönem karşılaştırmasına göre (aynı satın alma gücü, yani reel) |
| Şirket türü | Mevduat kalemi varsa BANK, teknik bölüm dengesi varsa INSURANCE, yoksa INDUSTRIAL. Bankaya sanayi oranı uygulanmaz |
| İyileşen çeyrek | **Sanayi:** FAVÖK marjı yıllık ↑ ve Net Borç/FAVÖK çeyreklik ↓ (±0,05 tolerans). **Banka:** ROE yıllık ↑ ve beklenen zarar karşılığı/krediler çeyreklik ↑ değil (±0,1 puan tolerans). **Sigorta:** teknik marj yıllık ↑ ve ROE çeyreklik ↓ değil. Veri eksikse veya son 12 ay FAVÖK'ü ≤ 0 ise UNDETERMINED |

### Kalite kapısı ([quality.py](bist_harness/quality.py))
| Seviye | Ne zaman |
|---|---|
| HARD_BLOCK | 10.09.2026 sonrası tarih; bilinmeyen hisse veya fiyat yok; sıfır/negatif fiyat; açıklanamayan >%25 sıçrama; as_of sonrası bilanço; fiyat-bilanço dönem uyumsuzluğu |
| ANALYSIS_UNSAFE | Temel veri sorusunda bilanço yok; dönem veriyle kapsanmıyor; işlem günlerinin >%5'i eksik |
| INVESTIGATE | **Ana** istatistikte <5 gözlem (tüm olaylar, örneklem içi, işlem sayısı) |
| PASS_WITH_WARNINGS | 5–9 gözlem; koşul alt grupları veya örneklem dışında az gözlem; tek bir gözlem ortalamayı belirliyor; eksik pencere; ±%10 limit üstü hareket; sermaye artırımı düzeltmesi; eski bilanço; makro boşluk |

Eşikler `quality.THRESHOLDS`, seviyeler `quality.SEVERITY` içinde.

---

## 8. Bilinen sınırlamalar

- **Çeyreklik FAVÖK marjı (Ç2–Ç4):** Fintables'tan 0,1–1 puan sapabilir. KAP'ta amortisman sadece kümülatif veriliyor, TMS 29 döneminde çeyreklik değer farklı birimdeki iki raporun farkından türetiliyor.
- **TÜFE yayın tarihleri:** "Ertesi ayın 3'ü" kuralıyla yaklaşık olarak belirleniyor.
- **Piyasa değeri bazlı oranlar (F/K, PD/DD):** Bedelsiz artırım olan şirketlerde yanıltıcı olabilir, ikincil metrik olarak kullanılmalı.
- **Örneklem büyüklüğü:** 2,7 yıllık veri, bazı koşullu analizlerde küçük örneklem demek. Araçlar bunu uyarı olarak raporluyor.
- **Kaynak şartları:** Yahoo Finance verisi eğitim amacıyla, kaynağın kullanım şartlarına tabi olarak kullanılıyor. Repo gizli.

---

## 9. Geliştirici notları

- **Dosya kodlaması:** Python dosyaları UTF-8 (BOM'suz). Windows PowerShell 5.1'de `Get-Content`/`Set-Content` ile dosya düzenleme Türkçe karakterleri bozar. Bu projede bir kez `fundamentals.py`'deki "Cari Dönem" etiketleri bozuldu ve tüm metrikler boş geldi. Düzenlemeyi editörde ya da Python ile yap.
- **MCP:** `mcp` 2.x kullanılıyor. `FastMCP` değil `from mcp.server.mcpserver import MCPServer`; araç şeması `tool.input_schema`.
- **Önbellek:** `fundamentals.get_fundamental_metrics` sonuçları süreç içinde önbelleğe alınıyor. KAP indeksini yeniden kurarsan süreci yeniden başlat.
- **Sabitler:** Hisse evreni ve sektör grupları `config/universe.csv`'de. Yeni emsal eklemek için satır ekle; fiyatı ilk çağrıda iner, temel veri için KAP indeksinin de yeniden kurulması gerekir.
- **Testler:** Ağ gerektirmez. Bilinmeyen hisse testi Yahoo'ya bir istek atar ve "veri yok" cevabını kullanır.

---

## 10. Sıradaki işler

1. **Harness ([4b]):**
   - 17 adımlı durum makinesi ve her adımda izinli araç tablosu (doküman 23. bölüm).
   - Kanıt paketi: gözlenen bağlam ve sonucu destekleyen kanıtlar (E1, E2, …); kanıtta olmayan sayı açıklamada geçerse reddedilir.
   - İzin verilen eylem seti: HOLD, WATCH, INVESTIGATE, POTENTIAL_CATCH_UP_CANDIDATE, TECHNICAL_REVERSAL_CANDIDATE, FUNDAMENTAL_IMPROVEMENT_CANDIDATE, REJECT_SIGNAL, ANALYSIS_UNSAFE.
   - SQLite karar kaydı, replay ve insan onayı.
2. **Haber ve konuşma:** `get_news_events` KAP bildirimlerine bağlanacak (onay bekliyor); video listesi bekleniyor.
3. **Strateji varyantları A–E** ve aynı backtest metrikleriyle karşılaştırılması.
4. **Model (5. adım):**
   - Temel model seçimi (1–8 milyar parametre; Qwen ailesi düşünülüyor).
   - İnce ayar verisi araçların gerçek çıktılarıyla üretilecek: dört senaryo, güvenlik ve red örnekleri, farklı hisse ve tarihler.
   - QLoRA eğitimi, GGUF'a çevirme, Ollama'da çalıştırma.
   - Not: Python 3.14 ile eğitim kütüphaneleri uyumsuz olabilir, eğitim ayrı bir ortamda (örneğin Python 3.11 veya Colab) yapılabilir.
5. **Değerlendirme:** A–E harness deneyleri; sayısal halüsinasyon, hatalı araç çağrısı, kanıtsız sonuç ve tekrarlanabilirlik metriklerinin otomatik ölçümü; temel model ile ince ayarlı modelin karşılaştırması; raporlar ve canlı demo.
