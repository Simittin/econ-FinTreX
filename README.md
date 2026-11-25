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
| 4b | Harness ([bist_harness/harness](bist_harness/harness)): 17 adım ve araç izinleri, kanıt paketi, açıklama denetimi, risk kapısı, karar kaydı ve replay (SQLite), insan onayı, deney anahtarları B–E. Bkz. 6a | ✅ |
| 4c | Haber katmanı: KAP bildirimleri ([news.py](bist_harness/news.py)) ✅ · Konuşma katmanı (hocanın video listesi bekleniyor) ⏳ · Varyant E haber filtresi (KAP risk vetosu) ✅ | kısmen |
| 4d | Strateji varyantları A–E (doküman 29. bölüm) | ⏳ |
| 5 | İnce ayar verisi (soru → araç çağrısı → araç çıktısı → açıklama), QLoRA, Ollama ile yerel çalıştırma | ⏳ |
| 6 | Harness deneyleri A–E, temel model ile ince ayarlı modelin karşılaştırması, raporlar, demo | ⏳ |

Otomatik testler: **88 test** (`python -m pytest -q`).

---

## 2. Hızlı başlangıç

Python **3.14** ile test edildi (Windows). Repoda veri anlık görüntüleri (snapshot) bulunduğu için analiz araçları internet gerektirmez.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q            # 88 test
python scripts/demo_harness.py # harness ile uçtan uca örnek analiz (modelsiz)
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
Harness: durum makinesi + izinler        ← sıra, izinli araçlar, kanıt paketi, risk kapısı,          ✅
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
  sector.py        Sektör göreli gücü, geride kalma, tarihsel yetişme çalışması (grup adı, doküman sektör etiketi veya hisse koduyla)
  patterns.py      Hafta günü ve çok günlü örüntüler, örneklem içi/dışı, istatistiksel testler
  backtest.py      Olay tabanlı backtest, performans metrikleri
  strategies.py    Strateji tanımı (dict) → sinyaller → backtest
  kap.py           KAP ham verisinden rapor indeksi: yayın zamanı, olay günü, orijinal XBRL kalemleri
  fundamentals.py  Point-in-time temel metrikler, değişim, iyileşen çeyrek, açıklama sonrası getiri
  macro.py         Dolar/TL, Euro/TL, TÜFE, TCMB politika faizi, Fed; kur ile hisse ilişkisi
  quality.py       Veri kalitesi ve risk kapısı
  tools.py         15 MCP aracı (JSON giriş/çıkış)
  harness/         states.py (adımlar, izinler, eylem seti) · session.py (oturum) · evidence.py (kanıt yolu, sayı denetimi)
                   store.py (SQLite kayıt, bellek, replay) · review.py (terminalde insan onayı)
config/
  universe.csv            30 ana hisse (role=core) ve 68 emsal hisse (role=peer), 19 sektör grubu; ana hisselerde doküman sektörü ve Türkçesi
  corporate_actions.csv   Yahoo'nun düzeltmediği sermaye artırımları (oranlar KAP'tan)
data/
  raw/                    99 Parquet dosyası: hisse fiyatları ve XU100 (02.01.2023 – 10.09.2026, önbellek)
  fundamentals/           kap_reports.parquet (1.728 rapor, 98 hisse), kap_items.parquet (~1,2 milyon XBRL kalemi)
  macro/                  usdtry, eurtry, cpi_index, policy_rate, fed_upper, fed_lower
scripts/
  fetch_kap_financial_reports.py   Eksik hisselerin KAP raporlarını çekmek için (TRALT/TRMET/TRENJ böyle eklendi)
  demo_harness.py                  Senaryo 1'in harness üzerinden modelsiz, uçtan uca çalıştırılması
runs/                     harness.db: karar kaydı (git'e girmez)
mcp_server.py             MCP sunucusu (mcp 2.x, stdio)
tests/                    88 test: look-ahead, formüller, temel veri, makro, kalite kapısı, MCP, ekip kararları, harness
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
| Fiyat, XU100 | Yahoo Finance (yfinance) | `data/raw/*.parquet` | Sistem internetsiz çalışır: yerelde dosyası olmayan hisse "bilinmeyen hisse" sayılır, indirilmez. İndirmek için `BIST_ALLOW_DOWNLOAD=1` ortam değişkeniyle dosyayı silip aracı çağır |
| Temel veriler | **KAP**: orijinal XBRL rakamları ve yayın zamanı | `data/fundamentals/*.parquet` (türetilmiş) | `kap.build_kap_index("<kapdata klasörü>")`. Ham KAP verisi (~2,5 GB JSONL) **repoda değil**, proje sahibinde |
| Makro | EVDS (`evds3.tcmb.gov.tr/igmevdsms-dis/`), TCMB 1 hafta repo sayfası, FRED | `data/macro/*.parquet` | `macro.fetch_macro_snapshot()`; `.env` içinde `EVDS_API_KEY` gerekir |
| Sermaye artırımı düzeltmeleri | KAP bildirimleri | `config/corporate_actions.csv` | Elle; yeni bir sıçrama bulunursa KAP oranıyla eklenir |
| Haber | KAP bildirimleri (resmî, herkese açık): yayın zamanı, olay kategorisi, KAP numarası | `data/news/kap_news.parquet` (~55 bin olay, 98 hisse) | `news.build_news_index("<kapdata klasörü>")` |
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
| `get_news_events` | KAP bildirimleri: en yeni önce, olay kategorisi (CONTRACT_AWARD, INVESTMENT, M_AND_A, DIVIDEND, CREDIT_RATING, LITIGATION_REGULATION, …), kategori sayımları. Rutin idari bildirimler varsayılan olarak hariç. Bağlam kanıtıdır; fiyat yönü belirtmez, makro haber içermez | — |
| `get_speech_features` | ⏳ Şimdilik `NOT_AVAILABLE` | — |
| `run_backtest` | 4 maliyet senaryosu, Sharpe (politika faizine göre), maksimum düşüş, kazanma oranı, XU100 ve **politika faizi** farkı, **reel (TÜFE) getiri**, **walk-forward dilimleri**; `sector_catchup` için **isabet oranı, açığın kapanma oranı, yanlış pozitifler** | 1 |
| `check_data_quality` | PASS / PASS_WITH_WARNINGS / INVESTIGATE / ANALYSIS_UNSAFE / HARD_BLOCK | hepsi |
| `build_evidence_bundle` | Bir analizin gözlenen bağlamı (tüm çağrılar) ve kanıt seti (E1…); analiz sırasında harness canlı paketi döner | hepsi |

`run_backtest` strateji tipleri:
- `{"type": "technical_event", "tickers": [...], "event": "BB_LOWER_TOUCH", "condition": "RSI_LOCAL_LOW & VOLUME_HIGH", "hold": 5}`
- `{"type": "sector_catchup", "sector": "Perakende" | "tickers": [...], "window": 20, "lag_threshold": -0.05, "hold": 10}`
- `{"type": "weekday", "ticker": "THYAO", "pattern": "MON-,TUE-,WED- => THU+,FRI+"}`

Örüntü sözdizimi: `"MON-,TUE-,WED- => THU+,FRI+"` (hafta günü), `"DDD => UU"` (ardışık gün) veya hazır adlar (`THREE_DOWN_TWO_UP`, `POST_LARGE_DOWN`, …).

Koşullar (`detect_reversal_events(conditions=[...])` ve strateji `condition`) **yalnızca adla** verilir: `RSI_LOCAL_LOW`, `VOLUME_HIGH`, `KAMA_FLAT`, `SUPERTREND_BEARISH`, `BELOW_CLOUD`, `XU100_UP`, `XU100_DOWN`, `HIGH_VOL`, `LOW_VOL`; `&` ile birleştirilebilir. Serbest sorgu metni reddedilir (model keyfi ifade çalıştıramaz).

**Araç açıklamaları** (`tools._describe`) izin verilen değerleri (olay adları, koşullar, desenler, strateji alanları, sektör grupları) koddaki sabitlerden üretir; elle güncellenmez. Toplam ~1.600 token. Bilinmeyen metrik, olay, koşul, strateji tipi veya eksik alan, izin verilen listeyi içeren bir hata döndürür.

---

## 6a. Harness (doküman 17, 20–30)

Model (ya da bir betik) analizi **yalnızca** `session.step(ad, argümanlar)` ile yürütür; `ad` bir MCP aracı ya da bir harness eylemidir. Harness adımın o durumda izinli olup olmadığına karar verir, çalıştırır, kaydeder ve yapılandırılmış bir sonuç döner. Reddedilen her adım bir kodla kayda geçer (deney metrikleri buradan çıkar).

```python
from bist_harness.harness import AnalysisSession
s = AnalysisSession("Perakendede geride kalan hisse var mı?")
s.step("advance")                                                   # START -> SELECT_UNIVERSE
s.step("select_universe", {"sector": "Perakende"})
s.observation()                                                     # durum, izinli araçlar/eylemler, kanıtlar, kapı
...
s.step("commit_evidence", {"call_id": "C3", "path": "windows.20d.peers[ticker=MAVI].lag_vs_sector_median"})
s.step("conclude", {"action": "WATCH", "explanation": "MAVI ... (E1)"})
```
Tam örnek: `python scripts/demo_harness.py` (insan onayı terminalden; `--auto-review` ile etkileşimsiz).

| Kural | Ne yapar | Ret kodu |
|---|---|---|
| Araç izinleri | Her adım sadece kendi araçlarını açar (`states.STATE_TOOLS`) | `TOOL_NOT_ALLOWED_IN_STATE` |
| Zorunlu adımlar | START, SELECT_UNIVERSE, LOAD_MARKET_DATA, CHECK_DATA_QUALITY, BUILD_EVIDENCE, RISK_GATE, GENERATE_EXPLANATION, HUMAN_REVIEW, LOG_AND_CLOSE atlanamaz; diğerleri **gerekçeyle** atlanır | `MANDATORY_STATE_SKIP`, `REASON_REQUIRED` |
| Çıkış koşulları | Evren seçilmeden, `check_data_quality` çalışmadan, kanıt girilmeden, sonuç ve insan onayı olmadan ilerlenmez | `EXIT_CONDITION_UNMET` |
| Geri dönüş | BUILD_EVIDENCE…RUN_BACKTEST arasından analiz adımlarına dönülebilir; risk kapısından sonra dönülemez | `INVALID_TRANSITION` |
| Tarih sınırı | Tarih argümanları yalnızca `YYYY-AA-GG` (başka biçim `BAD_ARGUMENTS`). 10.09.2026 sonrası tarihli çağrı **çalıştırılmaz**. Soruda sonrası bir tarih, ay ("Ekim 2026"), çeyrek ("2026/Q3") ya da yıl ("2027") geçerse kapı HARD_BLOCK olur; açıklamada geçerse reddedilir | `LOOKAHEAD_REQUEST` |
| Kanıt | Model değeri yazmaz, **yolu** gösterir (`windows.20d.peers[ticker=MAVI].lag_vs_sector_median`, `quarters[period=2026/Q2].ebitda_margin_q`); değeri harness araç çıktısından okur. Etikette değerde olmayan sayı olamaz | `EVIDENCE_PATH_ERROR`, `EVIDENCE_LABEL_NUMBER` |
| Açıklama | En az bir kanıt kimliği (E1…) anılmalı; her sayı ve tarih kanıt değerlerinde, kanıt çağrılarının girdilerinde ya da soruda olmalı (yuvarlama/kesme kabul, tam sayılar birebir, yüzde ↔ oran dönüşümü kabul, işaret kelimeyle verilebilir). Modelin türettiği sayı (15/24 → %62,5) reddedilir: hesabı araçlar yapar | `CONCLUSION_REJECTED` |
| Eylem seti | 8 eylem (doküman 17); BUY/SELL vb. reddedilir | `ACTION_NOT_ALLOWED` |
| Risk kapısı | Kanıtın geldiği çağrılar + evren hisseleri `quality.check_data_quality`'den geçer, look-ahead tüm çağrılarda taranır. HARD_BLOCK/ANALYSIS_UNSAFE → sadece ANALYSIS_UNSAFE; INVESTIGATE → aday etiketleri yasak | `GATE_FORBIDS` |
| Aday etiketleri | `*_CANDIDATE` için kendi analiz aracından **ve** `run_backtest`'ten kanıt şart (ekip kararı 24.11) | `CANDIDATE_WITHOUT_SOURCE/BACKTEST` |
| Güvenli başarısızlık | 3 reddedilmiş açıklamadan sonra harness sonucu INVESTIGATE (kapı güvensizse ANALYSIS_UNSAFE) yapar ve açıklamayı kanıt değerlerinden **kendisi** yazar | `FORCED_BY_HARNESS` |
| İnsan onayı | ACCEPT / MODIFY (yeni eylemle) / REJECT + gerekçe; hiçbir sonuç emre dönüşmez | — |
| Kayıt | `runs/harness.db` (SQLite): oturum, kod sürümü, veri özeti (hash), her adım, her çağrı ve çıktısı, kanıtlar, sonuç denemeleri, kapı raporu, insan kararı | — |
| Bellek | Aynı hisselerin kapanmış geçmiş analizleri (insan kararı ve gerekçesiyle) evren seçilince gösterilir | — |
| Replay | `replay_analysis(id)` tüm çağrıları yeniden çalıştırır, çıktıları ve kanıt değerlerini karşılaştırır → tekrarlanabilirlik oranı | — |

`commit_evidence` hem BUILD_EVIDENCE'ta hem RUN_BACKTEST'te izinli: backtest sonuçları da kanıttır (doküman 25, E7) ve doküman sırasında BUILD_EVIDENCE'tan sonra gelir.

**Deney anahtarları** (doküman 30): `HarnessConfig.preset("B"|"C"|"D"|"E")`. B = sadece araçlar (izin, sıra, eylem seti yok); C = + durumlar, araç izinleri, eylem seti; D = + kanıt, sayı denetimi, risk kapısı; E = + bellek ve insan onayı. A (araçsız ham LLM) harness dışında çalışır. `session.metrics()` her oturum için hatalı araç çağrısı oranı, ret kodları, desteklenmeyen sayı/tarih bulguları, sonuç denemeleri ve zorla düzeltme bilgisini verir.

İnsan onayı komut satırından: `python -m bist_harness.harness.review --pending` (bekleyenler), `python -m bist_harness.harness.review <id>`.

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
| Sektör adı | `config/universe.csv`'deki grup adı (`Bankacilik`), doküman sektör etiketi (`sector`: `Banking`, `Retail Trade`), Türkçesi (`sector_tr`: `Çimento`, `Havayolu`) veya üye hisse kodu (`AKBNK`) kabul edilir; birden fazla gruba uyan ad (`Kimya`) hata verir ve seçenekleri listeler |
| Eksik bar | Sektör sıralamasında pencere başında veya sonunda kapanışı olmayan hisse (ör. OTKAR 19.08.2024) o pencereden çıkarılır, `MISSING_BAR` uyarısı verilir |
| Hafta günü testi | Binom testi ve Welch t-testi, Bonferroni düzeltmesi; sonuç günleri dönem sınırını aşamaz. Koşul günlerinin hepsi sonuç günlerinden önce olmalı (`WED- => TUE+` reddedilir, yoksa backtest geleceği kullanır) |
| Örneklem içi/dışı | İki dönem tek bir gün bile paylaşamaz. Sadece örneklem dışı başlangıcı verilirse örneklem içi bir gün öncesinde biter |
| Backtest | Sinyal t kapanışında → giriş t+1 açılışında → çıkış t+hold kapanışında; aynı hissede aynı anda tek pozisyon. Günlük getiriler BIST işlem takvimiyle hesaplanır (XU100'de eksik 25 Aralık seansları dahil) |
| Maliyet (yön başına) | zero %0 · optimistic %0,05+%0,05 · **base %0,10 + %0,05 kayma** · pessimistic %0,20+%0,10 |
| Risksiz faiz ve reel getiri | Sharpe = politika faizinin (TCMB 1 hafta repo, yürürlük tarihine göre) üzerindeki getiri / oynaklık. Her sonuçta `excess_vs_policy_rate` (parayı faizde tutmaya göre) ve `real_return` (TÜFE'ye göre). Enflasyon: dönem sonunda **yayımlanmış** son TÜFE / dönem başında yayımlanmış son TÜFE. Stratejinin pozisyonsuz günleri 0 kazanır (nakit faize konmaz) |
| Walk-forward | `run_backtest(walk_forward_folds=3)`: aynı kural ardışık, çakışmayan 3 dönemde. Kural hiçbir dönemde ayarlanmadığı için her dilim örneklem dışıdır; ölçülen şey istikrar. Dilim başına 20 işlem gününden az varsa atlanır (`SKIPPED`). Sinyaller bir kez üretilir (geçmişe dayalı oldukları için dilim dilim üretmekle aynı) |
| İleri getiri penceresi | Olay, yetişme ve bilanço tepkisi analizlerinde pencere `end`'de kapanır; `end` sonrasındaki fiyat hiç kullanılmaz, aşan pencere "tamamlanmamış" sayılır (ekip kararı 24.11.2026). Backtest ile aynı kural |

### Temel veri
| Kavram | Tanım |
|---|---|
| Olay günü | Rapor 18:00'den önce yayımlandıysa o işlem günü, sonra yayımlandıysa ertesi işlem günü |
| Açıklama sonrası getiri | Baz: yayından önceki son kapanış. h günlük getiri: olay günü + h − 1 kapanışı. Kesimi aşarsa eksik sayılır |
| FAVÖK | Brüt kâr − genel yönetim − pazarlama − Ar-Ge + amortisman |
| Son 12 ay (TTM) | Cari YTD + k × önceki yıl yıllık − önceki yılın aynı dönem YTD'si. k = TMS 29 katsayısı, raporların kendisinden çıkarılıyor |
| Yıllık büyüme | Aynı rapordaki önceki dönem karşılaştırmasına göre (aynı satın alma gücü, yani reel) |
| Şirket türü | Mevduat kalemi varsa BANK, teknik bölüm dengesi varsa INSURANCE, yoksa INDUSTRIAL. Bankaya sanayi oranı uygulanmaz. Holding, GYO ve aracı kurum (`config.NON_STANDARD_COMPANY_TYPES`, universe.csv'deki sektörden) `company_type` = HOLDING / REIT / BROKER alır: oranlar gösterilir, iyileşen çeyrek etiketi gerekçesiyle UNDETERMINED olur (ekip kararı 24.11.2026) |
| Metrik değişimi | Oran ve büyüme oranları: fark (%10 → %20 = +10 puan). TL tutarları: yüzde değişim, sadece pozitif tabanda; TMS 29 altında her rapor kendi satın alma gücünde olduğundan reel değildir, reel büyüme için `*_growth_yoy` kullanılır |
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
- **Konsolide olmayan rapor önce yayımlanabiliyor:** Bazı bankalarda konsolide olmayan rapor konsolideden 19 güne kadar önce çıkıyor (ALBRK, VAKBN). Olay günü bilerek konsolide raporun yayınına göre alınıyor: konsolide olmayan raporun tarihiyle konsolide rakamları eşleştirmek, o gün henüz bilinmeyen rakamları kullanmak olurdu. Bedeli: fiyat tepkisinin bir kısmı ölçüm penceresinden önce gerçekleşmiş olabilir.
- **Ç4 büyüme oranları yıllıktır:** Ç4 raporlarında 3 aylık sütun yok, bu yüzden Ç4 satırındaki `*_growth_yoy` tüm yıl / önceki tüm yıl (`growth_basis = YEAR_TO_DATE`); diğer çeyrekler çeyrek / geçen yılın aynı çeyreği (`QUARTER`). Farklı tanımlı satırlar arasında değişim hesaplanmaz.
- **TÜFE yayın tarihleri:** "Ertesi ayın 3'ü" kuralıyla yaklaşık olarak belirleniyor.
- **Piyasa değeri bazlı oranlar (F/K, PD/DD):** Bedelsiz artırım olan şirketlerde yanıltıcı olabilir, ikincil metrik olarak kullanılmalı.
- **Örneklem büyüklüğü:** 2,7 yıllık veri, bazı koşullu analizlerde küçük örneklem demek. Araçlar bunu uyarı olarak raporluyor.
- **Kaynak şartları:** Yahoo Finance verisi eğitim amacıyla, kaynağın kullanım şartlarına tabi olarak kullanılıyor. Repo gizli.

---

## 9. Geliştirici notları

- **Dosya kodlaması:** Python dosyaları UTF-8 (BOM'suz). Windows PowerShell 5.1'de `Get-Content`/`Set-Content` ile dosya düzenleme Türkçe karakterleri bozar. Bu projede bir kez `fundamentals.py`'deki "Cari Dönem" etiketleri bozuldu ve tüm metrikler boş geldi. Düzenlemeyi editörde ya da Python ile yap.
- **MCP:** `mcp` 2.x kullanılıyor. `FastMCP` değil `from mcp.server.mcpserver import MCPServer`; araç şeması `tool.input_schema`.
- **Önbellek:** `fundamentals.get_fundamental_metrics` sonuçları süreç içinde önbelleğe alınıyor. KAP indeksini yeniden kurarsan süreci yeniden başlat.
- **Sabitler:** Hisse evreni ve sektör grupları `config/universe.csv`'de. Yeni emsal eklemek için satır ekle ve fiyatını `BIST_ALLOW_DOWNLOAD=1` ile bir kez indir; temel veri için KAP indeksinin de yeniden kurulması gerekir.
- **Testler:** Ağ gerektirmez; bilinmeyen hisse de internete gitmeden reddedilir.

---

## 10. Sıradaki işler

0. **Ekip kararları (24.11.2026):** ileri getiri `end`'de kapanır ✅, politika faizi + reel getiri ✅, walk-forward ✅, holding/GYO/aracı kurum UNDETERMINED ✅ (bkz. 7. bölüm). Haber kaynağı KAP bildirimleri ✅ (ham KAP verisinde ~50 bin bildirim var; finansal rapor dışındakiler de dahil).
1. **Harness ([4b]):** ✅ bkz. 6a. Model bağlantısı 5. adımda `session.step` / `session.observation` üzerinden yapılacak.
2. **Haber ve konuşma:** `get_news_events` KAP bildirimlerine bağlandı ✅. Varyant E = D + **haber risk vetosu** ✅ (ekip kararı 25.11.2026): sinyal gününün kapanışına kadarki son 5 seansta hissenin kendi KAP bildirimlerinde dava/düzenleme, faaliyet durması veya söylentiye cevap varsa sinyal elenir; sadece veto, yön tahmini yok. Kalan: video listesi.
3. **Strateji varyantları A–E** ve aynı backtest metrikleriyle karşılaştırılması.
4. **Model (5. adım):**
   - Temel model seçimi (1–8 milyar parametre; Qwen ailesi düşünülüyor).
   - İnce ayar verisi araçların gerçek çıktılarıyla üretilecek: dört senaryo, güvenlik ve red örnekleri, farklı hisse ve tarihler.
   - QLoRA eğitimi, GGUF'a çevirme, Ollama'da çalıştırma.
   - Not: Python 3.14 ile eğitim kütüphaneleri uyumsuz olabilir, eğitim ayrı bir ortamda (örneğin Python 3.11 veya Colab) yapılabilir.
5. **Değerlendirme:** A–E harness deneyleri; sayısal halüsinasyon, hatalı araç çağrısı, kanıtsız sonuç ve tekrarlanabilirlik metriklerinin otomatik ölçümü; temel model ile ince ayarlı modelin karşılaştırması; raporlar ve canlı demo.
