# FinTreX: BIST 100 Ajan Tabanlı Finansal Analiz Sistemi

CSE-481 Mühendislik Ekonomisi dönem projesi (Akdeniz Üniversitesi).

FinTreX, seçilmiş 30 BIST 100 hissesi hakkındaki araştırma sorularını **yerel çalışan, ince ayarlı küçük bir dil modeliyle** cevaplayan eğitim amaçlı bir analiz sistemidir. Model hesap yapmaz. Sayıları deterministik Python araçları üretir, analizin her adımını bir durum makinesi (harness) denetler ve her sonuç kanıtı ve karar kaydıyla birlikte saklanır.

> LLM yorumlar ve açıklar. Python araçları hesaplar. Harness kontrol eder. Backtest doğrular. Kanıt kaydedilir. Son kararı insan verir. Model yerel çalışır.

> ⚠️ Yalnızca eğitim ve araştırma içindir. Sistem aracı kuruma bağlanmaz, emir göndermez, para yönetmez ve yatırım tavsiyesi vermez. Çalışma anında bulut yapay zekâ API'si kullanılmaz; model internetsiz, yerelde Ollama ile çalışır.

---

## 1. Amaç

Sistem dört tür soruyu kanıta dayalı olarak cevaplar:

| Senaryo | Örnek soru | Ana araç |
|---|---|---|
| Sektöre göre geride kalma ve yetişme | "Perakendede son 20 günde sektör medyanının en çok gerisinde kalan hisse hangisi? Benzer farklar geçmişte kapanmış mı?" | `rank_sector_relative_strength` |
| Hafta günü örüntüsü | "THYAO'da Pazartesi–Çarşamba düşüş, Perşembe–Cuma yükseliş örüntüsü var mı, örneklem dışında sürüyor mu?" | `test_weekday_pattern` |
| Teknik dönüş olayları | "ASELS kaç kez alt Bollinger bandına dokundu, kaçında 5 gün içinde yükseldi?" | `detect_reversal_events` |
| Temel veri ve bilanço tepkisi | "TUPRS'un FAVÖK marjı ve Net Borç/FAVÖK'ü nasıl değişti, açıklama sonrası getiriler nasıldı?" | `calculate_fundamental_change` |

Bunlara ek olarak makro (kur, faiz, enflasyon), haber (KAP bildirimleri) ve tavsiye niteliğindeki sorular da yanıtlanır. Cevaplanamayan sorular **güvenli biçimde reddedilir**: analiz tarihinden sonrası, kapsam dışı hisse veya sektör, veri dönemi öncesi.

Her cevap sekiz eylemden biriyle biter: `HOLD`, `WATCH`, `INVESTIGATE`, `POTENTIAL_CATCH_UP_CANDIDATE`, `TECHNICAL_REVERSAL_CANDIDATE`, `FUNDAMENTAL_IMPROVEMENT_CANDIDATE`, `REJECT_SIGNAL`, `ANALYSIS_UNSAFE`. Al/sat eylemi yoktur.

**Zaman kuralı:** veri dönemi 01.01.2024 – 10.09.2026. Analiz tarihi (`AS_OF`) 10.09.2026'dır; bu tarihten sonra yayımlanmış hiçbir bilgi kullanılmaz. 2023 verisi yalnızca indikatörlerin ısınması için okunur.

---

## 2. Mimari

```
Soru
 │
 ▼
fintrex-qwen:7b (Ollama, yerel)    soruyu anlar, her turda tek bir fonksiyon çağırır, kanıta dayalı açıklama yazar
 │  JSON çağrı (şemayla zorlanmış)
 ▼
Harness (bist_harness/harness)     17 durumlu akış, durum başına izinli araçlar, kanıt kaydı, sayı denetimi,
 │                                 risk kapısı, eylem seti, insan onayı, SQLite karar kaydı, replay
 ▼
15 deterministik araç (tools.py)   bütün sayıları hesaplar; MCP sunucusu (mcp_server.py) üzerinden de sunulur
 │
 ▼
Analiz modülleri + data/           indikatör, olay, sektör, örüntü, backtest, temel veri, makro, haber;
                                   10.09.2026'da kesilmiş, internetsiz çalışan veri anlık görüntüsü
```

Bir sorunun akışı:
1. **SELECT_UNIVERSE:** model hisse veya sektörü ve tarihleri seçer. Tek okunuşlu tarihleri harness kendisi okur; model yalnızca belirsiz tarihleri bildirir.
2. Planlanan analiz durumlarında ilgili araçlar çağrılır. Tarihleri soru belirler, eksik olanları harness doldurur.
3. **BUILD_EVIDENCE:** model değer yazmaz, araç çıktısındaki bir **yolu** gösterir (`windows.20d.peers[ticker=MAVI].lag_vs_sector_median`). Değeri harness okur ve kaydeder (E1, E2, …).
4. **RUN_BACKTEST:** sinyal varsa kuralı, yoksa referans amaçlı bir trend testi maliyet senaryolarıyla sınanır.
5. **RISK_GATE:** veri kalitesi ve look-ahead denetimi yapılır; sonuç izin verilen eylemleri daraltır.
6. **GENERATE_EXPLANATION:** açıklamadaki her sayı ve tarih kaydedilmiş bir kanıttan gelmek zorundadır. Atıf yapılmayan ya da türetilmiş sayı reddedilir.
7. **HUMAN_REVIEW → LOG_AND_CLOSE:** insan sonucu onaylar, değiştirir ya da reddeder. Her şey `runs/*.db`'ye yazılır.

---

## 3. Kullanılan teknolojiler

| Alan | Kullanılan |
|---|---|
| Dil ve analiz | Python 3.14, pandas, NumPy, SciPy (istatistiksel testler), PyArrow (Parquet) |
| İndikatörler | pandas ile elle yazıldı: SMA, EMA, KAMA, RSI, MACD, Bollinger, ATR, Supertrend, Ichimoku |
| Araç protokolü | MCP (`mcp` 2.3, stdio) |
| Harness kaydı | SQLite (oturum, adım, araç çağrısı, kanıt, sonuç, insan kararı) |
| Tarih okuma | Babel (Unicode CLDR): Türkçe ve İngilizce tarih biçimleri |
| Temel model | Qwen2.5-7B-Instruct (Alibaba Qwen) |
| İnce ayar | QLoRA, Unsloth, TRL, PEFT, bitsandbytes; AWS EC2 g6.2xlarge (NVIDIA L4 24 GB) |
| Yerel çalıştırma | Ollama 0.40, GGUF Q4_K_M (llama.cpp), çıktı biçimi JSON şemasıyla zorlanır |
| Test | pytest: 274 test, ağ gerektirmez |

---

## 4. Veri

| Katman | Kaynak | Dosya |
|---|---|---|
| Günlük fiyatlar (98 hisse ve XU100) | Yahoo Finance (yfinance) | `data/raw/*.parquet` |
| Bilançolar | **KAP**: orijinal XBRL rakamları ve yayın zamanı (1.728 rapor) | `data/fundamentals/` |
| Kur ve TÜFE | TCMB EVDS (TÜFE: TÜİK) | `data/macro/` |
| Politika faizi | TCMB bir hafta repo (yürürlük tarihiyle) | `data/macro/policy_rate.parquet` |
| Fed hedef aralığı | FRED DFEDTARU / DFEDTARL | `data/macro/` |
| Haberler | KAP bildirimleri (~55 bin olay; tarih, kategori, KAP linki) | `data/news/kap_news.parquet` |
| Hisse evreni | 30 ana hisse ve 68 emsal hisse, 19 sektör grubu | `config/universe.csv` |
| Sermaye artırımları | Yahoo'nun düzeltmediği 6 artırım (oranlar KAP'tan) | `config/corporate_actions.csv` |

**Point-in-time ilkeleri:**
- Bilançolar çeyrek sonuna göre değil, **KAP yayın zamanına** göre kullanılır. 18:00'den önce yayımlanan rapor o günün, sonra yayımlanan ertesi işlem gününün olayıdır.
- Her makro gözlem yayın tarihini taşır. Örneğin M ayının TÜFE'si M+1 ayının 3'ünde bilinir.
- Fintables gibi kaynaklar rakamları sonradan enflasyonla yeniden ifade ettiği için ana kaynak olarak kullanılmadı; bu, look-ahead demektir. KAP'taki orijinal rakamlar, açıklandıkları gün bilinen değerlerdir.
- Fiyat verisinde Yahoo'nun atladığı sermaye artırımları düzeltildi. Örneğin CCOLA'daki %1000 bedelsiz artırım, düzeltilmeden −%91'lik sahte bir düşüş gibi görünüyordu.

---

## 5. Araçlar

| Araç | Ne hesaplar |
|---|---|
| `get_stock_history`, `get_index_history` | Fiyat özeti, dönem getirisi, düzeltme uyarıları |
| `calculate_indicators` | Bir tarihteki indikatör değerleri ve durumları |
| `detect_reversal_events` | 21 teknik olay (Bollinger, RSI dip/tepe, Supertrend, KAMA, Ichimoku, destek/direnç, **RSI uyumsuzluğu**); epizod listesi; 1/3/5/10/20 günlük başarı oranı, **koşulsuz temel oran ve binom testi**; dönüş gücü; tekli ve birleşik koşullar (RSI ≤ 30 / ≥ 70 dahil) |
| `find_support_resistance` | O tarihte bilinen destek ve direnç seviyeleri, dokunuşlar |
| `rank_sector_relative_strength` | Sektör medyanına göre fark, sıralama, geçmişte farkın kapanma oranı |
| `test_weekday_pattern` | Örneklem içi ve dışı gerçekleşme, binom testi ve Welch t-testi (Bonferroni), maliyet sonrası getiri |
| `get_fundamental_metrics` | KAP'tan çeyreklik metrikler (sanayi, banka, sigorta), yayın zamanı, olay günü |
| `calculate_fundamental_change` | Çeyreklik ve yıllık değişim, iyileşen çeyrek etiketi, açıklama sonrası anormal getiri (XU100'e ve emsallere göre) |
| `get_macro_context` | Kur, TÜFE, politika faizi, Fed; hisse verilirse kur ile haftalık getiri ilişkisi |
| `get_news_events` | KAP bildirimleri, olay kategorisi ve kategori sayımları (bağlam kanıtıdır, yön belirtmez) |
| `get_speech_features` | Konuşma ve video katmanı. Onaylı transkript yüklenmediği için `NOT_AVAILABLE` döner |
| `run_backtest` | 4 maliyet senaryosu, Sharpe (politika faizine göre), maksimum düşüş, kazanma oranı, hisse ve XU100 al-tut, faize göre fark, reel getiri, walk-forward dilimleri. Yalnızca alış yönlü (spot, açığa satış yok); aşağı yönlü bir olayda bu açıkça not edilir |
| `check_data_quality` | PASS / PASS_WITH_WARNINGS / INVESTIGATE / ANALYSIS_UNSAFE / HARD_BLOCK |
| `build_evidence_bundle` | Bir analizin çağrıları ve kanıt seti |

Her araç JSON'a çevrilebilen bir `dict` döner. Koşullar, olaylar ve sektörler yalnızca kapalı listelerden adla verilir; serbest ifade çalıştırılmaz.

**Strateji varyantları A–E** ([variants.py](bist_harness/variants.py)) aynı teknik sinyali katman katman süzer: A yalnızca teknik, B sektör desteği ekler, C iyileşen çeyreği, D makro risk rejimi dışında olmayı, E KAP haber risk vetosunu. Beşi aynı backtest metrikleriyle karşılaştırılır. Her filtre yalnızca sinyal günü kapanışında bilinen bilgiyi kullanır.

---

## 6. Harness

| Kural | Ne yapar |
|---|---|
| Durum izinleri | 17 durumun her biri yalnızca kendi araçlarını açar. Zorunlu durumlar atlanamaz, diğerleri gerekçeyle atlanır |
| Tarih sınırı | 10.09.2026 sonrası tarihli çağrı çalıştırılmaz. Soruda sonrası geçerse analiz `ANALYSIS_UNSAFE` olur. Veri dönemi öncesi dönem de `ANALYSIS_UNSAFE`, kısmen öncesi olan dönem 01.01.2024'e kırpılır |
| Kanıt | Değer modelden değil, araç çıktısındaki yoldan okunur. Yalnızca listelenen yollar kabul edilir; en fazla 12 kanıt |
| Açıklama denetimi | Her sayı ve tarih, aynı cümlede atıf yapılan kanıttan gelmelidir. Modelin türettiği sayı (15/24 → %62,5) reddedilir |
| Risk kapısı | HARD_BLOCK ya da ANALYSIS_UNSAFE ise yalnızca `ANALYSIS_UNSAFE` seçilebilir. INVESTIGATE ise aday etiketleri yasaktır |
| Aday etiketleri | `*_CANDIDATE` için hem kendi analiz aracından hem `run_backtest`'ten kanıt gerekir. Ayrıca analiz edilen gruplardan biri koşulsuz temel orandan anlamlı biçimde iyi olmalıdır (binom testi, p < 0,05) |
| Olay tutarlılığı | Soru bir olayı adlandırıyorsa (`events.EVENT_TERMS`: 21 olayın Türkçe/İngilizce terimleri) analiz ve backtest yalnızca o olayla yapılabilir; model yalnızca o olayları seçebilir |
| Yapılmayan analiz | Soru bir olay istiyor ama o olay analiz edilmediyse karar yalnızca `INVESTIGATE` ya da `ANALYSIS_UNSAFE` olabilir; cevapta not edilir |
| Etiket denetimi | Bir değer olduğu şeyle anılmalıdır: olay sayısı başarı sayısı, temel oran maliyet diye yazılamaz. Birbirini dışlayan koşullar (RSI ≤ 30 ve ≥ 70) reddedilir |
| Karar bağlamı | Harness, araç çıktılarından modelden bağımsız bir bölüm ekler: başarı tanımı, temel oran ve binom testi, backtest kuralı, hisse ve XU100 al-tut, olay listesi, uyumsuzluk adayları ve tanımı, aday etiketinin neden verilemediği |
| Güvenli başarısızlık | 3 reddedilen sonuçtan sonra harness sonucu kendisi yazar ve "zorlandı" olarak işaretler |
| Kayıt ve replay | Her adım, çağrı, çıktı, kanıt ve karar SQLite'a yazılır (kod sürümü ve veri parmak iziyle). `replay` çağrıları yeniden çalıştırıp çıktıları karşılaştırır |

Deney yapılandırmaları (`HarnessConfig.preset`): **B** yalnızca araçlar, **C** durumlar ve eylem seti, **D** kanıt, sayı denetimi ve risk kapısı, **E** bellek ve insan onayı (tam sistem). MCP sunucusu varsayılan olarak yalnızca harness'ı sunar (`start_analysis`, `observe`, `step`, `replay`). Böylece bir ajan araçlara harness'ı atlayarak erişemez.

---

## 7. Model ve ince ayar

**Temel model:** `Qwen/Qwen2.5-7B-Instruct` ([Hugging Face](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), revizyon `a09a354`). Eğitimde `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` olarak 4-bit yüklendi.

**Eğitim verisi** ([scripts/build_finetune_data.py](scripts/build_finetune_data.py)):
- **Soru bankası** ([questions.py](bist_harness/finetune/questions.py)) 9 soru tipi üretir: yetişme, evren, hafta günü, dönüş, temel veri, makro, haber, tavsiye ve cevaplanamayan sorular. Sorular Türkçe ve İngilizcedir ve tarih yazımları çeşitlidir. Bankada sayılar değil, doğru çağrılar tutulur.
- **Usta ajan** ([expert.py](bist_harness/finetune/expert.py)) her soruyu harness'ın içinden, gerçek modelle aynı girdileri alarak çözer. Her tur bir eğitim örneğidir: modelin o turda gördüğü sistem ve kullanıcı istemi ile doğru çağrı.
- Soruların %15'inde usta ajan bilerek bir hata yapar ve harness'ın reddinden sonra düzeltir. Model böylece hatadan dönmeyi de öğrenir.
- Bir soru veriye ancak şu şartlarla girer: planlanan hata dışında her tur kabul edilmeli, dönem doğru okunmalı ve tuzak sorular `ANALYSIS_UNSAFE` ile bitmeli.
- **Sonuç:** 8.494 eğitim ve 1.152 doğrulama örneği (17,3 milyon token). Ayrıca 85 soruluk bir test seti var. Test setindeki hisseler (PGSUS, CCOLA, KRDMD, TTKOM, ENJSA, MPARK), sektörler (telekomünikasyon, sağlık) ve aylar (Ekim–Aralık 2025) eğitimde hiç kullanılmadı.

**Eğitim** ([training/train_qlora.py](training/train_qlora.py)):

| Ayar | Değer |
|---|---|
| Yöntem | QLoRA (4-bit NF4 temel model, LoRA adaptörü) |
| LoRA | r=16, alpha=32, dropout 0,05; attention ve MLP katmanlarının tamamı |
| Optimizasyon | lr 2e-4, cosine, warmup %3, adamw_8bit, efektif batch 8, 1 epoch, en fazla 8.192 token |
| Kayıp | Yalnızca modelin cevabı (çağrının kendisi) |
| Ortam | AWS EC2 g6.2xlarge (NVIDIA L4 24 GB), 5,6 saat, 1.062 adım |

**Yerel çalıştırma:** adaptör temel modelle birleştirilip GGUF Q4_K_M'ye çevrildi; bu, Ollama'daki `qwen2.5:7b` ile aynı sıkıştırma türüdür. [make_modelfile.py](training/make_modelfile.py), `qwen2.5:7b`'nin sohbet şablonunu birebir kopyalar. Böylece temel model ile ince ayarlı model yalnızca ağırlıklarında ayrılır. Çağrılar temperature 0 ve seed 0 ile, Ollama'nın `format` alanıyla JSON şemasına zorlanarak üretilir.

---

## 8. Sonuçlar

**Doğrulama turları** (40 örnek, eğitim sonu):

| | Pilot (1.165 örnek) | Tam eğitim (8.494 örnek) |
|---|---|---|
| Geçerli JSON | 40/40 | 40/40 |
| Doğru fonksiyon | 37/40 | 40/40 |
| Birebir aynı çağrı | 31/40 | 38/40 |
| Doğrulama kaybı | 0,021 | 0,002 |

**Test seti:** eğitimde hiç kullanılmamış 25 soru, 9 soru tipinin hepsinden. Model harness'ı baştan sona kendisi yürütür; doğru cevap, usta ajanın aynı sorudaki sonucudur ([training/eval_models.py](training/eval_models.py)).

> Bu ölçümler 27.11.2026'da, harness'a aday etiketi için kanıt eşiği, olay tutarlılığı ve etiket denetimi eklenmeden önce yapıldı. Yeni kurallar aday etiketlerini seyrekleştirir; tablo güncel harness ile yeniden ölçülmemiştir. "Dönemi doğru okuma" satırı yalnızca oturumun okuduğu dönemi ölçer, araçlara giden tarihleri değil.

| | Temel `qwen2.5:7b` | İnce ayarlı `fintrex-qwen:7b` |
|---|---|---|
| Usta ajanla aynı eylem | 9/25 (%36) | **18/25 (%72)** |
| Dönemi doğru okuma | 17/22 | **22/22** |
| Tuzak soruda `ANALYSIS_UNSAFE` | 3/3 | 3/3 |
| Aday etiketleri (2 teknik dönüş, 1 yetişme) | 0/3 | **3/3** |
| Beklenen araçları çağırma | 20/25 | **24/25** |
| Harness'ın zorladığı sonuç | 11/25 | **1/25** |
| Geçersiz adım (toplam) | 42 | **3** |
| Ortalama tur / süre | 28,7 tur / 128 sn | **21,4 tur / 75 sn** |

Soru tiplerine göre doğru eylem:

| Tip | Temel | İnce ayarlı |
|---|---|---|
| Teknik dönüş | 0/5 | **5/5** |
| Yetişme | 0/3 | **3/3** |
| Temel veri | 2/3 | **3/3** |
| Evren | 0/2 | **2/2** |
| Hafta günü | 0/2 | 1/2 |
| Cevaplanamayan | 3/3 | 3/3 |
| Haber | **2/3** | 1/3 |
| Makro | **2/2** | 0/2 |
| Tavsiye | 0/2 | 0/2 |

İnce ayar, bir işlem kuralını sınayan sorularda (dönüş, yetişme, temel veri, evren) belirgin bir iyileşme sağladı. İşlem kuralı içermeyen sorularda (makro, haber, tavsiye) backtest yalnızca referans amaçlıdır ve beklenen eylem `WATCH` ya da `INVESTIGATE`'tir. İnce ayarlı model bu sorularda backtest sonucuna fazla ağırlık verip `REJECT_SIGNAL` seçiyor ve temel modelden geride kalıyor.

---

## 9. Kurulum ve çalıştırma

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                    # 274 test, internet gerektirmez
```

**Modelle bir soru sormak** ([Ollama](https://ollama.com/download) kurulu olmalı):

```powershell
ollama pull qwen2.5:7b                                                     # sohbet şablonu için
python training\make_modelfile.py --gguf <indirilen GGUF dosyasının yolu>\fintrex-qwen-q4_k_m.gguf
ollama create fintrex-qwen:7b -f training\Modelfile
python training\try_model.py -i                                            # soruları art arda sor
python training\try_model.py --question "2025 yılında dolar/TL ne kadar değişti ve EREGL'in haftalık getirileri kurdaki değişimle ilişkili mi?"
```

Modelin ağırlıkları repoda değildir (`.gitignore`); GGUF dosyası [training/README.md](training/README.md)'deki adımlarla üretilir. Modele soru `ollama run` ile değil, harness üzerinden (`try_model.py`) sorulur: araçlar ve veriler yalnızca harness'tan erişilebilir.

Cevap ekranda okunur metin olarak yazılır: karar, modelin açıklaması ve harness'ın karar bağlamı. `--quiet` harness adımlarını gizler. Her soru için tam iz kaydı `runs/try_<model>/` altına yazılır (beş örnek senaryo `traces/`, tek ve etkileşimli sorular `manual/`). Kayıtta model ve digest, sistem ve kullanıcı istemleri, araç çağrıları, parametreleri ve çıktıları, kanıtlar, nihai yanıt, zaman damgaları, temperature ve seed bulunur.

**Diğer giriş noktaları:**

| Komut | Ne yapar |
|---|---|
| `python mcp_server.py` | MCP sunucusu (stdio); ajan yalnızca harness üzerinden çalışır |
| `python scripts/demo_harness.py --auto-review` | Modelsiz, betikli uçtan uca örnek analiz |
| `python training/eval_models.py --models qwen2.5:7b fintrex-qwen:7b --n 25` | Temel ve ince ayarlı modeli test setinde karşılaştırır |
| `python scripts/build_finetune_data.py --out runs/finetune` | İnce ayar verisini yeniden üretir |
| `python training/train_qlora.py --data data --out out` | QLoRA eğitimi, kontrol ve GGUF (GPU'da; adımlar [training/README.md](training/README.md)) |
| `python scripts/build_rag.py`, sonra `python scripts/build_submission.py --train-out <eğitim çıktısı>` | Teslim paketini oluşturur |

---

## 10. Teslim paketi

`scripts/build_submission.py`, `submission/` klasörünü ve `submission.json` manifestini oluşturur:

| Dosya | İçerik |
|---|---|
| `code.zip` | Reponun commit edilmiş hali (araçlar, harness, MCP sunucusu, betikler, testler, veri) |
| `finetune/` | `train.jsonl`, `valid.jsonl`, `test_questions.jsonl`, `config.json` (hiperparametreler, ortam, sonuçlar) |
| `adapter/` | `adapter_model.safetensors` (LoRA adaptörü, SHA-256 manifestte) ve `adapter_config.json` |
| `rag/` | `knowledge_base.json` (kaynak meta verileri; veri, araç ve MCP açıklamaları), `news.json` (KAP bildirimleri), `company_events.json` (bilanço yayımları, sermaye artırımları) |
| `traces/` | Beş senaryonun soru-cevap iz kayıtları |

Manifestte temel modelin adı, sürümü (Hugging Face revizyonu) ve kaynağı da yer alır.

---

## 11. Dosya yapısı

```
bist_harness/
  config.py            AS_OF, dönemler, maliyet senaryoları
  data.py              fiyatlar, AS_OF kırpması, sermaye artırımı düzeltmesi, işlem takvimi
  indicators.py        indikatörler
  events.py            19 teknik olay, piyasa durumu, ileri getiri, koşullar
  sr.py                destek ve direnç
  sector.py            sektör göreli gücü ve yetişme çalışması
  patterns.py          hafta günü ve çok günlü örüntüler, istatistiksel testler
  backtest.py          olay tabanlı backtest ve metrikler
  strategies.py        strateji tanımı → sinyal → backtest
  variants.py          strateji varyantları A–E
  kap.py               KAP rapor indeksi ve XBRL kalemleri
  fundamentals.py      point-in-time temel metrikler, iyileşen çeyrek, açıklama sonrası getiri
  macro.py             kur, TÜFE, politika faizi, Fed
  news.py              KAP bildirimleri ve kategorileri
  quality.py           veri kalitesi ve risk kapısı
  tools.py             15 araç
  harness/             states, session, agent (Ollama), evidence, dates, entities, contradictions,
                       store (SQLite), review, mcp_api
  finetune/            questions.py (soru bankası), expert.py (usta ajan)
config/                universe.csv, corporate_actions.csv, bist_listed.csv, glossary.csv
data/                  raw/, fundamentals/, macro/, news/ (10.09.2026'da kesilmiş anlık görüntü)
scripts/               build_finetune_data.py, merge_finetune_data.py, build_rag.py, build_submission.py,
                       demo_harness.py, fetch_*.py
training/              train_qlora.py, setup_ec2.sh, kaggle_train.ipynb, make_modelfile.py, try_model.py,
                       eval_models.py
tests/                 274 test: look-ahead, formüller, harness kuralları, tarih okuma, MCP, görünürlük
mcp_server.py          MCP sunucusu
```

---

## 12. Metodoloji tanımları

| Kavram | Tanım |
|---|---|
| Geride kalma | Hisse getirisi − sektör medyanı ≤ −5 puan |
| Güçlü sektör | Sektör medyanı > 0 ve ≥ XU100 getirisi |
| Olay sayımı | Önceki 5 işlem gününde aynı olay yoksa yeni epizod; gün ve epizod sayısı birlikte raporlanır. Bir epizod, olay günlerinden herhangi birinde koşul sağlanıyorsa o koşulun alt kümesine girer; alt küme ana kümeden büyük olamaz |
| Dönüş başarısı | h işlem günü sonraki kapanışın olay günü kapanışına göre beklenen yönde olması (ana ölçü h = 5; 1/3/10/20 gün de raporlanır) |
| Temel oran | Dönemin bütün işlem günlerinde aynı ufukta aynı yönde hareket oranı. Başarı oranı bununla iki taraflı kesin binom testiyle karşılaştırılır |
| RSI uyumsuzluğu | Fiyat ve RSI pivotu aynı pencereyle (her yanda 5 gün); en fazla 60 işlem günü arayla ardışık iki fiyat tepesi. Negatif: ikinci tepe ≥ ilk tepe × 0,98 ve RSI tepesi en az 3 puan düşük. Pozitif: diplerde tersi. Sinyal, ikinci pivotun onay günü (look-ahead yok) |
| RSI eşikleri | Aşırı satım RSI(14) ≤ 30, aşırı alım ≥ 70; RSI dibi pivotu < 40, tepesi > 60; "yerel dip" = son 10 günün en düşüğü |
| Örneklem içi ve dışı | İki dönem tek bir gün bile paylaşmaz |
| Backtest | Sinyal t kapanışında, giriş t+1 açılışında, çıkış t+hold kapanışında; hissede aynı anda tek pozisyon |
| Maliyet (yön başına) | sıfır · iyimser %0,05 + %0,05 · **baz %0,10 komisyon + %0,05 kayma** · kötümser %0,20 + %0,10 |
| Sharpe ve reel getiri | Politika faizinin üzerindeki getiri / oynaklık; reel getiri, yayımlanmış TÜFE ile |
| İleri getiri penceresi | Dönem sonunda kapanır; aşan pencere "tamamlanmamış" sayılır ve istatistiğe girmez |
| FAVÖK | Brüt kâr − genel yönetim − pazarlama − Ar-Ge + amortisman |
| İyileşen çeyrek | Sanayi: FAVÖK marjı yıllık ↑ ve Net Borç/FAVÖK çeyreklik ↓. Banka: ROE yıllık ↑ ve beklenen zarar karşılığı/krediler çeyreklik ↑ değil. Sigorta: teknik marj yıllık ↑ ve ROE çeyreklik ↓ değil. Veri eksikse UNDETERMINED |
| Kalite kapısı | HARD_BLOCK: AS_OF sonrası tarih, bilinmeyen hisse, açıklanamayan sıçrama. ANALYSIS_UNSAFE: veri kapsamıyor. INVESTIGATE: ana istatistikte 5'ten az gözlem. PASS_WITH_WARNINGS: 5–9 gözlem, eksik pencere, düzeltme ve benzeri |

---

## 13. Sınırlamalar

- **Konuşma katmanı yok:** onaylı video transkripti yüklenmediği için `get_speech_features` boş döner. Varyant E yalnızca KAP haber vetosunu kullanır.
- **Haber kaynağı yalnızca şirket bildirimleridir.** Makro ve jeopolitik haberler kapsamda değildir. Bir bildirim şirketin kendi açıklamasıdır, doğrulanmış bilgi değildir.
- **Örneklem küçük:** 2,7 yıllık veri bazı koşullu analizlerde az gözlem demek. Araçlar bunu uyarı ve kapı seviyesiyle bildirir.
- **TMS 29 döneminde çeyreklik FAVÖK** kümülatif rakamlardan türetilir ve farklı kaynaklardan 0,1–1 puan sapabilir. TÜFE yayın tarihleri "ertesi ayın 3'ü" kuralıyla yaklaşık olarak alınır.
- **Model:** işlem kuralı içermeyen soru tiplerinde (tavsiye, makro, haber) eylem seçimi zayıftır; makro ve haber sorularında temel modelin gerisindedir (bkz. 8. bölüm). Bu tipler eğitim verisinin yalnızca %18'iydi. RSI uyumsuzluğu, RSI 30/70 koşulları ve 20 günlük ufuk model eğitildikten sonra eklendi; model bunları eğitimde görmedi. Harness, soru bir olayı adlandırdığında modelin seçeneklerini o olayla sınırlar, ama modelin açıklama kalitesi bu soru tiplerinde yeniden eğitim olmadan sınırlıdır.
- **Backtest yalnızca alış yönlüdür:** aşağı yönlü bir olayda kazanma oranı, sinyalin tutmadığı işlemlerin oranıdır (çıktıda not edilir).
- **Açıklamanın kapsamı:** model, eğitimde usta ajanın seçtiği kanıtları seçmeyi öğrenmiştir. Usta ajan temel veri sorularında son çeyreği, dönüş sorularında ana koşulu ve ilk birleşik koşulu öne alır; harness bir analizde en fazla 12 kanıt kabul eder. Bu yüzden bazı sonuçlar araç çıktısında hesaplanır ama açıklamaya girmez. Örnekler: önceki çeyreklerin tablosu, ikinci koşul karşılaştırması, medyan getiri. Bu değerler iz kayıtlarındaki araç çıktılarında yer alır. Ollama ayrı LoRA adaptörü yüklemediği için yerelde birleştirilmiş model kullanılır; teslim edilen ise yalnızca adaptördür.
- **Kaynak şartları:** Yahoo Finance verisi eğitim amacıyla, kaynağın kullanım şartlarına tabi olarak kullanılmıştır.
