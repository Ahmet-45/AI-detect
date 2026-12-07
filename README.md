# İz: Türkçe yapay zekâ metni dedektörü

Metin yapıştırırsın ya da PDF, DOCX veya TXT dosyası yüklersin. İz metni bölümlere ayırır ve her bölüme bir "AI skoru" (0–100) verir. Yapay zekâ ile yazılmış olabilecek kısımları işaretler ve sonucu ikinci bir modelin görüşüyle karşılaştırır.

## Sıfırdan kurulum

Gereksinimler: Windows, Python 3.11+ ve ikinci görüş için yaklaşık 8 GB VRAM'li bir NVIDIA GPU. GPU olmadan da çalışır, o zaman yalnızca sınıflandırıcı kullanılır.

```
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt

:: İnsan metinlerini indir (depoda yok, aşağıdaki "Veri lisansı" bölümüne bak)
.venv\Scripts\python tools\fetch_human.py --wiki 220 --news 60
.venv\Scripts\python tools\fetch_mc4.py --count 300
```

`data/ai/` içindeki yapay zekâ örnekleri depoda hazır geliyor. Uygulama ilk açılışta sınıflandırıcıyı bu verilerle otomatik eğitir (yaklaşık 1 dakika). İkinci görüş modeli (yaklaşık 18 GB) ilk açılışta Hugging Face'ten iner.

## Veri lisansı

- **`data/ai/`:** Gemini, ChatGPT ve Claude ile üretilmiş örnek metinler. Depoda yer alıyor.
- **İnsan metinleri depoda yok**, script'lerle indiriliyor:
  - Vikipedi (CC BY-SA 4.0) ve Vikihaber (CC BY 2.5), Wikimedia API üzerinden.
  - Web metinleri: [mC4](https://huggingface.co/datasets/allenai/c4) (ODC-BY). İçerdiği metinlerin telifi kendi sahiplerine ait olduğu için yeniden dağıtılmıyor.

## Çalıştırma

`baslat.bat` dosyasına çift tıkla. Tarayıcıda http://127.0.0.1:8000 açılır.

- Sınıflandırıcı hemen hazır olur.
- İkinci görüş modeli (Gemma 9B) 1–2 dakikada yüklenir. Bu sürede inceleme yapılabilir, yalnızca ikinci görüş görünmez.
- GPU'yu başka bir iş için boş tutmak istersen: `set IZ_NO_LM=1` yaptıktan sonra `baslat.bat`. Bu modda sınıflandırıcı ve veri sayfası çalışmaya devam eder.

## Nasıl çalışır?

**Ana motor: eğitilmiş sınıflandırıcı** (`app/classifier.py`)
- Karakter n-gram TF-IDF ve lojistik regresyon kullanır. CPU'da çalışır, milisaniyeler sürer.
- Türkçe sondan eklemeli bir dil. "özellikle", "önemli bir rol", "-ınız" gibi kalıplar kelime bölmeden yakalanır.
- Biçim izleri (parantez, rakam, satır yapısı) eğitimden önce silinir. Böylece model biçimi değil üslubu öğrenir.

**İkinci görüş: Türkçe dil modeli** (`app/lm.py`)
- `ytu-ce-cosmos/Turkish-Gemma-9b-v0.1`, 4-bit, yaklaşık 7 GB VRAM.
- Eğitim gerektirmez, metnin model için ne kadar tahmin edilebilir olduğunu ölçer (perplexity).
- Karara karışmaz, yanında gösterilir. İki görüş ayrışırsa arayüz uyarır.

## Ölçümler (2026-12-07, 730 metin)

| | Sınıflandırıcı | Gemma 9B (sıfır-atış) |
|---|---|---|
| Genel AUROC | **0,990** | 0,870 |
| ChatGPT | 1,000 | 0,918 |
| Gemini | 0,993 | 0,786 |
| Claude | 0,966 | 0,986 |
| Hiç görmediği kaynak (o model eğitimden tamamen çıkarılarak) | 0,96–1,00 | — |
| %1 yanlış alarmda yakalanan AI | %81 | %21 |

Sınıflandırıcının skorları çapraz doğrulamayla ölçüldü, yani her metin onu hiç görmemiş bir modelle skorlandı.

Sıfır-atış model karşılaştırması (`tools/compare_models.py`):

| Model | AUROC |
|---|---|
| Turkish-Gemma-9b | 0,870 |
| turkish-gpt2-large | 0,785 |
| Qwen3-4B | 0,784 |
| Turkish-Llama-8b | 0,774 |
| Qwen3-1.7B | 0,761 |

Bu karşılaştırmadan iki sonuç çıktı. Birincisi, boyuttan çok Türkçeye uyum önemli. İkincisi, en iyi sıfır-atış model bile eğitilmiş sınıflandırıcının çok gerisinde.

## Veri ve eğitim

Bütün işler arayüzden yapılabilir: **Veri ve model** sayfası (http://127.0.0.1:8000/#/veri).

1. **Prompt'u kopyala.** Gemini'ye ya da ChatGPT'ye gönder. Her cevapta ayraçlarla (`### METİN 1 ###` … `### SON ###`) ayrılmış 10 metin gelir. "Devam" butonu her basışta farklı bir üslup ister: öğrenci, samimi, resmî, kişisel. Böylece örnekler tek bir prompta benzemez.
2. **Cevabı yapıştır.** Kaynağı seç. Metinler bölünür ve ayrı dosyalara kaydedilir. Giriş ve kapanış cümleleri ile markdown işaretleri atılır, aynı metin iki kez eklenmez.
3. **Modeli eğit.** Yaklaşık 1 dakika sürer. Gemma'nın skorları `data/.lm_cache.json` dosyasında önbelleğe alındığı için yalnızca yeni metinler hesaplanır.

Komut satırından: `.venv\Scripts\python calibrate.py` (GPU gerekmeyen sürüm: `--no-lm`)

Eşikler:
- **"AI" eşiği:** İnsan metinlerinin en fazla %1'ine "AI" denecek şekilde seçilir.
- **"İnsan" eşiği:** Dengeli doğruluğun en yüksek olduğu nokta.
- İkisinin arası "belirsiz" sayılır.
- Bölüm düzeyinde ayrı eşikler kullanılır, çünkü 40–60 kelimelik parçalar daha az güvenilir.

Klasörler:
- `data/human/`: `wiki_*` (Vikipedi), `haber_*` (Vikihaber), `web_*` (mC4 2019–2020), `insan_*` (senin eklediklerin)
- `data/ai/`: `gemini_*`, `chatgpt_*`, `claude_*`, `diger_*`
- `models/`: eğitilmiş sınıflandırıcı (`classifier.joblib`) ve raporu (`classifier.json`)

İnsan verisini çoğaltmak için:
- `python tools/fetch_human.py --wiki 300 --news 100`: Vikipedi ve Vikihaber.
- `python tools/fetch_mc4.py --count 300 --shard 1`: Web metinleri (blog, forum, kişisel yazı; ChatGPT öncesi).

**Önemli:** İnsan verisinde kişisel türler (blog, mektup, ödev) olmazsa sınıflandırıcı "kişisel üslup = AI" diye öğrenir. Web verisi eklenmeden önce kişisel insan metinlerinin %39'una yanlışlıkla "AI" diyordu.

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `app/classifier.py` | Sınıflandırıcı: eğitim, çapraz doğrulama, eşikler, kaydetme |
| `app/lm.py` | İkinci görüş dil modeli (perplexity, Fast-DetectGPT) |
| `app/metrics.py` | AUROC, eşik seçimi, etiketleme |
| `app/analysis.py` | Metni bölümlere ayırır, iki görüşü toplar, genel sonucu çıkarır |
| `app/calibration.py` | Veri ekleme, eğitim işi, Gemma önbelleği |
| `app/extract.py` | PDF, DOCX ve TXT dosyalarından metin çıkarır |
| `app/main.py` | FastAPI sunucusu |
| `static/` | Web arayüzü |
| `calibrate.py` | Eğitimin komut satırı sürümü |
| `tools/compare_models.py` | Sıfır-atış dil modellerini karşılaştırır |
| `config.json` | İkinci görüş modeli, yöntemi, eşikleri, bölüm boyutları |

## Sınırlar

- Kısa metinlerde (80 kelimenin altı) sonuç güvenilmezdir.
- Bütün AI örnekleri benzer promptlarla üretildi. Çok farklı bir yazım talimatıyla üretilmiş metinlerde başarı düşebilir. Çeşitli örnekler ekledikçe bu risk azalır.
- İnsanın elden geçirdiği ya da başka kelimelerle yeniden yazdırılmış yapay zekâ metinleri kaçabilir.
- Sonuç bir tahmindir. Tek başına birini suçlamak için kullanılmamalı.

## Sonraki adımlar

- Her kaynaktan birkaç yüz örneğe ulaşınca BERTurk ince ayarını dene ve sınıflandırıcıyla karşılaştır.
- Kendi yazdığın, gerçekten insan yazısı olduğunu bildiğin metinleri "İnsan yazısı" olarak ekle.

## Lisans

Kod [MIT lisansı](LICENSE) ile yayımlanmıştır: adın korunması şartıyla herkes kullanabilir, değiştirebilir ve paylaşabilir. İnsan metinleri depoda yoktur, kaynak lisansları için "Veri lisansı" bölümüne bak.
