# FinTreX — BIST 100 Agentic Financial Analytics Harness

CSE-481 Mühendislik Ekonomisi dönem projesi (Akdeniz Üniversitesi, Dr. Alper Özcan).

Seçilmiş 30 BIST 100 hissesi için **eğitim amaçlı** bir finansal araştırma sistemi. Sistem tek bir "al/sat" tahmin modeli değil:

> LLM yorumlar ve açıklar. Python araçları hesaplar. Harness kontrol eder. Backtest doğrular. Kanıt kaydedilir. Son kararı insan verir. Model yerel çalışır.

> ⚠️ Bu proje yalnızca eğitim ve araştırma içindir. Bir aracı kuruma bağlanmaz, emir göndermez, gerçek para yönetmez ve yatırım tavsiyesi vermez.

## Durum

| Adım | İçerik | Durum |
|---|---|---|
| 1 | Veri katmanı, indikatörler, olay tespiti, sektör ve hafta günü analizi, backtest | ✅ Tamamlandı |
| 2–3 | Temel veriler (Fintables + KAP açıklama tarihleri), makro (TCMB/EVDS, TÜİK, Fed), veri kalitesi kapısı | ⏳ |
| 4 | MCP sunucusu, durum makinesi, kanıt paketi, karar kaydı ve yeniden oynatma | ⏳ |
| 5 | İnce ayar verisi, QLoRA eğitimi, Ollama ile yerel çalıştırma | ⏳ |
| 6 | Değerlendirme (A–E harness deneyleri), raporlar | ⏳ |

## Point-in-time kuralları

| Ayar | Değer |
|---|---|
| Analiz dönemi | 01.01.2024 – 10.09.2026 |
| Analiz tarihi (`AS_OF`) | 10.09.2026 |
| İndikatör ısınma verisi | 2023 (yalnızca indikatörlerin ilk değerleri için; olay ve istatistiklere girmez) |

- 10.09.2026'dan sonraki hiçbir satır veri katmanından çıkmaz ([data.py](bist_harness/data.py)).
- Her indikatör ve olay, t günü için yalnızca t ve öncesindeki veriyi kullanır. RSI dipleri ve pivotlar doğrulandıkları gün olay sayılır. Ichimoku Chikou çizgisi geçmişle karşılaştırılarak kullanılır.
- İleri getirisi `AS_OF` sonrasına taşan olaylar ve işlemler istatistiklere katılmaz, ayrıca sayılıp raporlanır.
- [tests/test_no_lookahead.py](tests/test_no_lookahead.py) bunu otomatik doğrular: göstergeler ve olaylar kesilmiş veriyle yeniden hesaplanır ve sonuçların aynı kaldığı kontrol edilir.

## Kurulum

Python 3.14.2 ile test edildi.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

Fiyat verisi `data/raw/` altında sabitlenmiş Parquet dosyaları olarak repoda bulunur. Böylece her çalıştırma aynı veriyi kullanır ve internet gerekmez. Bir dosya eksikse ilk çağrıda Yahoo Finance'ten indirilir.

## Proje yapısı

```
bist_harness/
  config.py       Tarih sınırları, maliyet senaryoları, sabitler
  data.py         Yahoo Finance verisi, Parquet önbelleği, AS_OF kırpması
  indicators.py   SMA, EMA, KAMA, RSI, MACD, Bollinger, ATR, Supertrend, Ichimoku (pandas ile elle yazıldı)
  events.py       Teknik dönüş olayları, piyasa durumu etiketleri, ileri getiriler, koşul karşılaştırması
  sr.py           Doğrulanmış pivotlardan destek/direnç seviyeleri ve dokunuşlar
  sector.py       Sektör göreli gücü, geride kalma farkı, tarihsel yetişme (catch-up) çalışması
  patterns.py     Hafta günü ve çok günlü örüntüler (örneklem içi/dışı)
  backtest.py     Olay tabanlı backtest, performans metrikleri
  strategies.py   Strateji tanımı (dict) → sinyaller → backtest
config/
  universe.csv    30 ana hisse ve 68 emsal hisse, 19 sektör grubu
data/raw/         Sabitlenmiş fiyat verisi (02.01.2023 – 10.09.2026)
tests/            Look-ahead testleri, formül doğruluk testleri, analiz testleri
```

## Kullanım örnekleri

```python
from bist_harness.sector import rank_sector_relative_strength, laggard_catchup_study
from bist_harness.patterns import test_weekday_pattern
from bist_harness.events import reversal_event_report
from bist_harness.strategies import backtest_strategy

# Senaryo 1: Sektörün gerisinde kalan hisse ve tarihsel yetişme oranı
rank = rank_sector_relative_strength(tickers=["BIMAS", "MGROS", "MAVI"], windows=(20,))
study = laggard_catchup_study(sector="Perakende")   # 5/10/20 günlük isabet ve yanlış pozitifler

# Senaryo 2: Hafta günü örüntüsü, örneklem içi ve dışı ayrı
wk = test_weekday_pattern("THYAO", "MON-,TUE-,WED- => THU+,FRI+",
                          in_sample=("2024-01-01", "2025-12-31"),
                          out_sample=("2026-01-01", "2026-09-10"))

# Senaryo 3: Alt Bollinger dokunuşları, tekli ve birleşik koşullar
rep = reversal_event_report("ASELS", "BB_LOWER_TOUCH")

# Backtest: sinyal t kapanışında, giriş t+1 açılışında
bt = backtest_strategy({"type": "technical_event", "tickers": ["ASELS"],
                        "event": "BB_LOWER_TOUCH", "hold": 5})
```

Sektör adı Türkçe karakter ve büyük/küçük harf farkına duyarsızdır ("Bankacılık sektörü", "perakende" gibi). Hisse listesi açıkça verilirse sektör grubu yerine o liste kullanılır.

## Metodoloji tanımları

| Kavram | Tanım |
|---|---|
| Geride kalma farkı | Hisse getirisi − sektör medyanı (medyana hissenin kendisi de dahil) |
| Geride kalan (laggard) | Farkın −5 puan veya daha düşük olması |
| Güçlü sektör | Sektör medyanı > 0 **ve** aynı pencerede ≥ XU100 getirisi |
| Yetişme başarısı | Sonraki 5/10/20 günde diğer emsallerin medyanından daha iyi getiri. Fark tamamen kapandıysa "gap closed" ayrıca raporlanır. |
| Olay sayımı | İstatistikler epizodlar üzerinden hesaplanır: önceki 5 işlem gününde aynı olay yoksa yeni epizod başlar. Gün sayısı ve epizod sayısı birlikte raporlanır. |
| Dönüş başarısı | 5 işlem günü sonra fiyatın beklenen yönde hareket etmiş olması |
| Hafta günü örüntüsü | Binom testi ve Welch t-testiyle koşulsuz getiriyle karşılaştırılır. Sonuç günleri dönem sınırını aşamaz. Çoklu test için Bonferroni düzeltmesi uygulanır. |
| Backtest zamanlaması | Sinyal t kapanışında → giriş t+1 açılışında → çıkış t+hold kapanışında. Aynı hisse için aynı anda tek pozisyon. |

**İşlem maliyeti (yön başına).** Gerçek işlem yapılmasa da, kuralın maliyetten sonra kârlı olup olmayacağını görmek için tüm senaryolar raporlanır:

| Senaryo | Komisyon | Kayma (slippage) |
|---|---|---|
| zero | %0 | %0 |
| optimistic | %0.05 | %0.05 |
| **base** | **%0.10** | **%0.05** |
| pessimistic | %0.20 | %0.10 |

## Veri kaynakları

| Katman | Kaynak | Durum |
|---|---|---|
| Fiyat, XU100 | Yahoo Finance (yfinance), bölünme ve temettü düzeltmeli | ✅ |
| Temel veriler | Fintables, KAP açıklama tarihleri | ⏳ |
| Makro | TCMB/EVDS, TÜİK, Federal Reserve | ⏳ |
| Haber ve konuşma | Yasal erişilebilir kaynaklar, hocanın onayladığı videolar | ⏳ |

Emsal hisseler (`role=peer`) yalnızca sektör medyanı için referans olarak kullanılır. Analiz evreni 30 ana hissedir. Yahoo Finance verisi eğitim amacıyla, kaynağın kullanım şartlarına tabi olarak kullanılır.
