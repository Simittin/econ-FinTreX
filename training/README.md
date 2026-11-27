# İnce ayar: AWS'de eğitim, yerelde Ollama

Qwen2.5-7B-Instruct, harness turlarıyla QLoRA yöntemiyle bir kez AWS'deki bir GPU'da eğitilir. Çıkan GGUF dosyası indirilir ve yerelde, internetsiz olarak Ollama ile çalıştırılır. Final sistemde bulut API'si yoktur; bulut yalnızca eğitim için kullanılır.

| Dosya | Nerede çalışır | Ne yapar |
|---|---|---|
| [setup_ec2.sh](setup_ec2.sh) | AWS makinesi | Unsloth'u ve llama.cpp'nin quantize aracını kurar |
| [train_qlora.py](train_qlora.py) | AWS makinesi | Eğitim → hızlı kontrol → GGUF Q4_K_M |
| [make_modelfile.py](make_modelfile.py) | Yerel | Ollama Modelfile'ı, `qwen2.5:7b` ile **aynı** sohbet şablonuyla yazar |
| [try_model.py](try_model.py) | Yerel | Modeli harness'ta hocanın 5 sorusuyla dener |

Veri [scripts/build_finetune_data.py](../scripts/build_finetune_data.py) ile üretilir. `train.jsonl` ve `valid.jsonl` dosyalarındaki her satır bir harness turudur: modelin o turda aldığı mesajın birebir aynısı ve usta ajanın çağrısı.

> **Yapılan eğitimler:**
> - Pilot: Kaggle T4'te 1.165 örnekle. Doğrulama turlarında 40 çağrının 31'i birebir aynı.
> - Tam eğitim: AWS g6.2xlarge'da (NVIDIA L4) 8.494 örnekle, 5,6 saat. Doğrulama turlarında 40 çağrının 40'ında doğru fonksiyon, 38'inde birebir aynı çağrı; doğrulama kaybı 0,002.

---

## Kaggle ile (kota beklemeden, ücretsiz)

[kaggle_train.ipynb](kaggle_train.ipynb) aynı `train_qlora.py` betiğini çalıştırır.

1. **Datasets → New Dataset** bölümünde `fintrex-ft` adıyla yeni bir veri seti oluştur. Şu üç dosyayı yükle: `train.jsonl`, `valid.jsonl`, `train_qlora.py`. Hazır kopyaları `runs/kaggle_upload/` klasöründe.
2. **Code → New Notebook → File → Import Notebook** ile `training/kaggle_train.ipynb` dosyasını içe aktar.
3. Ayarlar:
   - **Accelerator:** GPU T4 x2. Unsloth P100'ü desteklemez.
   - **Internet:** On. Bu ayar için telefon doğrulaması gerekir.
   - **Add Input:** `fintrex-ft`.
4. Hücreleri bir kez elle çalıştır ve kurulumun hata vermediğini gör. Sonra **Save Version → Save & Run All** ile tam çalıştırmayı başlat. Bu modda tarayıcı kapansa da çalışma sürer.
5. Bitince sürümün **Output** sekmesinden `out/fintrex-qwen-q4_k_m.gguf`, `tokens.json`, `check.json` ve `train_log.json` dosyalarını indir. Sonra 5. adıma geç.

**Tam veri birden fazla oturumda eğitilir.** T4'te 17,4 milyon token için yaklaşık 14 saat eğitim gerekir. Kaggle oturumu ise en fazla 12 saat sürer. Her oturum `MAX_HOURS` saat (varsayılan 5) eğitir, `out/ckpt`'ye checkpoint kaydeder ve durur. Sonraki oturumda **Add Input → Notebook Output Files** ile bu notebook'un en son sürümü eklenir; notebook checkpoint'i bulur ve eğitime oradan devam eder. Eğitimi bitiren son oturum check ve GGUF'u üretir. Veri seti dosyaları `runs/kaggle_full/` klasöründedir.

GGUF'un ara dosyaları (yaklaşık 35 GB) `/tmp`'ye yazılır, çünkü Kaggle'ın çıktı klasörü 20 GB ile sınırlı. T4 bf16 desteklemez; betik fp16'ya kendisi geçer. Kaggle oturumu en fazla 12 saat sürer.

## 0. Bir kez: GPU kotası

Yeni AWS hesaplarında GPU makinesi kotası çoğu zaman **0**'dır.

1. Konsolda **Service Quotas → AWS services → Amazon EC2** bölümüne git.
2. **"Running On-Demand G and VT instances"** kotası için **8** vCPU iste.
3. Bölge olarak `eu-central-1` (Frankfurt) ya da `us-east-1` seçilebilir. Talep hangi bölgede açıldıysa makine de o bölgede açılmalıdır.

Onay birkaç saat, bazen bir gün sürebilir.

## 1. Makineyi aç (EC2 → Launch instance)

- **AMI:** "Deep Learning OSS Nvidia Driver AMI GPU PyTorch … (Ubuntu 22.04)"
- **Tip:** `g5.2xlarge` (A10G 24 GB, 32 GB RAM). Saati yaklaşık 1,2 $; fiyat bölgeye göre değişir. `g6.2xlarge` (L4 24 GB) da olur.
  - `g5.xlarge` daha ucuz ama 16 GB RAM, LoRA'yı modelle birleştirme adımı için sınırda kalır.
- **Disk:** 150 GB gp3.
- **Key pair:** Yeni bir `.pem` oluştur ve indir.
- **Security group:** Yalnızca SSH (22), kaynak olarak "My IP".

## 2. Dosyaları yükle (yerel PowerShell)

```powershell
$IP = "<makinenin public IP'si>"
$KEY = "C:\fintrex\fintrex.pem"
icacls $KEY /inheritance:r /grant:r "$($env:USERNAME):R"   # ssh, herkesin okuyabildiği anahtarı reddeder
ssh -i $KEY ubuntu@$IP "mkdir -p ~/fintrex/data"
scp -i $KEY training\setup_ec2.sh training\train_qlora.py ubuntu@${IP}:~/fintrex/
scp -i $KEY runs\kaggle_full\train.jsonl runs\kaggle_full\valid.jsonl ubuntu@${IP}:~/fintrex/data/
```

Tam veri `runs/kaggle_full/` klasöründe (8.494 eğitim, 1.152 doğrulama örneği). A10G'de 1 epoch yaklaşık 5 saat sürer. `--max-hours` gerekmez.

Yalnızca bu dosyalar yüklenir. `.env` ve veri klasörü **yüklenmez**.

## 3. Kur ve eğit (makinede)

```bash
ssh -i fintrex.pem ubuntu@<IP>
cd ~/fintrex && bash setup_ec2.sh                       # ~10 dk
source ~/ft/bin/activate
tmux new -s ft                                          # bağlantı koparsa eğitim sürer (tmux attach -t ft)
python train_qlora.py --data data --out out --epochs 1  # tam veri: eğitim ~5 saat, GGUF ~15 dk
```

Çıktılar `out/` klasörüne yazılır:
- `tokens.json`: gerçek token sayıları. Tam veri setinin eğitim süresini bundan hesaplayacağız.
- `check.json`: doğrulama turlarında modelin cevapları. Geçerli JSON mu, aynı fonksiyon mu, birebir aynı çağrı mı?
- `train_log.json`: kayıp (loss) eğrisi.
- `fintrex-qwen-q4_k_m.gguf`: yaklaşık 4,7 GB.

Bu dosyaları kontrol etmek için `cat out/tokens.json out/train_log.json | head -50` ve `python -c "import json;print(json.load(open('out/check.json'))['summary'])"` komutlarını kullanabilirsin.

## 4. İndir ve makineyi kapat

```powershell
scp -i $KEY ubuntu@${IP}:~/fintrex/out/fintrex-qwen-q4_k_m.gguf C:\fintrex\
scp -i $KEY ubuntu@${IP}:~/fintrex/out/tokens.json ubuntu@${IP}:~/fintrex/out/check.json ubuntu@${IP}:~/fintrex/out/train_log.json C:\fintrex\
scp -i $KEY -r ubuntu@${IP}:~/fintrex/out/lora C:\fintrex\                          # teslim edilecek adaptör (safetensors)
```

Teslimde yalnızca `lora/adapter_model.safetensors` verilir (`scripts/build_submission.py`). Yerelde birleştirilmiş GGUF (`fintrex-qwen-q4_k_m.gguf`) kullanılır, çünkü Ollama 0.40 ayrı LoRA adaptörü yüklemiyor ("LoRA adapters are no longer supported"). Bu GGUF, aynı adaptörün temel modelle birleştirilmiş halidir. `fintrex-lora-f16.gguf` da eğitimde üretilir, ama Ollama'da kullanılamaz.

İndirme bitince EC2'de makineyi **Terminate** et. Açık kalan makine saat başı ücretlendirilir. Sadece "Stop" edilirse de disk ücreti işlemeye devam eder.

## 5. Yerelde kur ve dene

1. Ollama'yı kur: https://ollama.com/download
2. Ardından:

```powershell
ollama pull qwen2.5:7b                                   # temel model (şablon ve karşılaştırma için)
python training\make_modelfile.py --gguf C:\fintrex\fintrex-qwen-q4_k_m.gguf
ollama create fintrex-qwen:7b -f training\Modelfile
python training\try_model.py --model fintrex-qwen:7b     # hocanın 5 sorusu
python training\try_model.py --model qwen2.5:7b          # aynı sorular, temel model
```

RTX 4050'nin 6 GB belleğine 7B Q4_K_M modeli 8k bağlamla sınırda sığar. Sığmayan kısım işlemciye taşar: model çalışır ama daha yavaştır.

## Ayarlar ve gerekçeleri

| Ayar | Değer | Neden |
|---|---|---|
| Temel model | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` | Ollama'daki `qwen2.5:7b` ile aynı model, 4-bit olarak yüklenir |
| LoRA | r=16, alpha=32, dropout 0,05, tüm attention ve MLP katmanları | Ekip planı |
| Öğrenme | lr 2e-4, cosine, warmup %3, batch 1 × gradient accumulation 8 | Ekip planı |
| Dizi uzunluğu | 8192 | Harness 8k bağlamla çalışır. Daha uzun örnekler atılır, sayıları `tokens.json`'da görünür |
| Kayıp | Yalnızca assistant cevabı (çağrının kendisi) | Model kuralları ve gözlemi ezberlemez, doğru çağrıyı öğrenir |
| `--keep-advance` | 1,0 | Düz `advance` turlarını seyreltme seçeneği; kullanılmadı, çünkü "ne zaman durmalı" kararı bu turlardan öğreniliyor. Hatadan dönme turları hiç atılmaz |
| GGUF | Q4_K_M | `qwen2.5:7b` ile aynı sıkıştırma. Karşılaştırmadaki fark yalnızca ince ayardan gelmeli |
